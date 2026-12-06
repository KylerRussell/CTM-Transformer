"""The CTM Transformer (ctm_transformer/ctm_transformer.py): starts as Dans exactly, every mechanism trains and acts."""
import pytest
import torch
from dataclasses import replace

from ctm_transformer.ctm_transformer import DANS, MECHANISMS, ctm_transformer_factory
from ctm_transformer.rdt_recipe import recipe_factory
from tests.test_lm_scale import batch, config, grads

CASES = [(), *[(m,) for m in MECHANISMS], MECHANISMS]
ZERO_INIT = {'neuron_models': 'nlm_scale', 'sync_query': 'sync_queries.0.weight', 'sync_output': 'sync_projection.weight', 'attention_sink': 'sink_gate'}


def pair(mechanisms, depth=4, checkpointing=False):
    c = replace(config('rdt'), max_thought_steps=depth)
    torch.manual_seed(0)
    model = ctm_transformer_factory(set(mechanisms), checkpointing=checkpointing)(c)
    dans = recipe_factory(DANS)(c)
    dans.load_state_dict({k: v for k, v in model.state_dict().items() if k in dans.state_dict()})
    return model, dans


@pytest.mark.parametrize('mechanisms', CASES)
@pytest.mark.parametrize('depth', [1, 4])
def test_untrained_ctm_transformer_is_dans_and_every_mechanism_gets_a_gradient(mechanisms, depth):
    model, dans = pair(mechanisms, depth)
    x, y = batch()
    with torch.no_grad():
        a, b = model(x, return_all_logits=True), dans(x, return_all_logits=True)
        assert torch.allclose(a['logits'], b['logits'], atol=1e-5)
        assert all(torch.allclose(p, q, atol=1e-5) for p, q in zip(a['all_logits'], b['all_logits']))
        assert torch.allclose(model(x, targets=y)['loss'], dans(x, targets=y)['loss'], atol=1e-5)
    loss = model(x, targets=y)['loss']
    loss.backward()
    params = dict(model.named_parameters())
    for m in mechanisms:
        if m == 'sync_query' and depth == 1:
            continue  # the query reads synchronization from earlier ticks; there are none at depth 1
        assert params[ZERO_INIT[m]].grad.abs().sum() > 0, m


@pytest.mark.parametrize('mechanism', MECHANISMS)
def test_each_mechanism_changes_the_output_once_its_zero_initialized_parameter_is_set(mechanism):
    model, _ = pair((mechanism,))
    x, _ = batch()
    with torch.no_grad():
        before = model(x)['logits']
        dict(model.named_parameters())[ZERO_INIT[mechanism]].normal_(std=0.1)
        if mechanism == 'sync_query':
            for layer in model.sync_queries:
                layer.weight.normal_(std=0.1)
        if mechanism == 'attention_sink':
            model.sink_keys.normal_(std=1.0)
            model.sink_gate.fill_(1.0)
        assert not torch.allclose(before, model(x)['logits'], atol=1e-4)


def test_checkpointed_execution_matches_plain_execution():
    torch.manual_seed(0)
    plain, _ = pair(MECHANISMS)
    checkpointed, _ = pair(MECHANISMS, checkpointing=True)
    checkpointed.load_state_dict(plain.state_dict())
    with torch.no_grad():
        for m in (plain, checkpointed):
            m.nlm_scale.normal_(std=0.1)
            m.sync_projection.weight.normal_(std=0.1)
            for layer in m.sync_queries:
                layer.weight.normal_(std=0.1)
    checkpointed.load_state_dict(plain.state_dict())
    plain.train()
    checkpointed.train()
    x, y = batch()
    a, b = plain(x, targets=y)['loss'], checkpointed(x, targets=y)['loss']
    a.backward()
    b.backward()
    ga, gb = grads(plain), grads(checkpointed)
    assert torch.allclose(a, b, atol=1e-6) and all(torch.allclose(ga[k], gb[k], atol=1e-5) for k in ga)


def test_synchronization_decay_has_a_gradient_and_reads_a_tick_count_independent_average():
    model, _ = pair(('sync_output',))
    sync = model.sync_out
    z = torch.randn(3, model.config.d_model)
    state = None
    for _ in range(5):
        state = sync.step(state, z)  # the same state every tick: the normalized average equals one tick's products
    assert torch.allclose(sync.read(state), z[:, sync.left] * z[:, sync.right], atol=1e-5)
    sync.read(state).sum().backward()
    assert sync.rho.grad is not None


def test_factory_rejects_unknown_mechanisms():
    with pytest.raises(ValueError):
        ctm_transformer_factory({'tick_memory'})


def test_the_fused_neuron_model_kernel_and_the_matmul_pair_products_match_their_definitions():
    from ctm_transformer.ctm_lm import NeuronLevelModels
    from ctm_transformer.ctm_transformer import NLM_HIDDEN, NLM_HISTORY, _neuron_mlp
    torch.manual_seed(0)
    nlm = NeuronLevelModels(12, NLM_HISTORY, NLM_HIDDEN)
    x = torch.randn(5, 12, NLM_HISTORY)
    assert torch.allclose(_neuron_mlp(x, nlm.first.weight, nlm.first.bias, nlm.second.weight, nlm.second.bias), nlm(x), atol=1e-6)
    model, _ = pair(('sync_output',))
    z = torch.randn(3, model.config.d_model)
    s = model.sync_out
    assert torch.allclose(s.products(z), z[:, s.left] * z[:, s.right], atol=1e-6)


def test_neuron_model_size_options_set_history_and_hidden_width():
    from dataclasses import replace
    from ctm_transformer.ctm_transformer import ctm_transformer_factory
    from tests.test_lm_scale import batch, config
    c = replace(config('rdt'), max_thought_steps=6)
    x, y = batch()
    default = ctm_transformer_factory({'neuron_models', 'nlm_activation'})(c)
    large = ctm_transformer_factory({'neuron_models', 'nlm_activation'}, options={'nlm_history': 8, 'nlm_hidden': 6})(c)
    assert default.nlms[0].first.weight.shape[1:] == (4, 8) and large.nlms[0].first.weight.shape[1:] == (8, 12)
    large(x, targets=y)['loss'].backward()  # 6 ticks, fewer than the history of 8: zero-padded
    assert large.nlms[0].first.weight.grad.abs().sum() > 0


def test_attention_sink_with_an_open_gate_is_attention_over_the_sink_and_the_causal_prefix():
    from torch.nn import functional as F
    model, _ = pair(('attention_sink',), depth=1)
    with torch.no_grad():
        model.sink_keys.normal_(std=1.0)
        model.sink_gate.fill_(1.0)
    B, H, S, dh = 2, model.core[0].attn.heads, 5, model.config.d_model // model.core[0].attn.heads
    q, k, v = torch.randn(B, H, S, dh), torch.randn(B, H, S, dh), torch.randn(B, H, S, dh)
    sink = model.sink_keys[0][None, :, None, :].expand(B, -1, 1, -1)
    zero = torch.zeros_like(q[:, :, :1])
    got = F.scaled_dot_product_attention(torch.cat((zero, q), 2), torch.cat((sink, k), 2), torch.cat((zero, v), 2), is_causal=True)[:, :, 1:]
    logits = torch.cat(((q * sink).sum(-1, keepdim=True), q @ k.transpose(-1, -2)), -1) / dh ** 0.5
    mask = torch.cat((torch.ones(S, 1, dtype=torch.bool), torch.ones(S, S, dtype=torch.bool).tril()), -1)
    weights = logits.masked_fill(~mask, float('-inf')).softmax(-1)
    assert torch.allclose(got, weights[..., 1:] @ v, atol=1e-5)


def test_ctm_loss_is_the_mean_of_the_min_loss_and_most_certain_tick_cross_entropy():
    from ctm_transformer.ctm_lm import ctm_loss
    c = replace(config('rdt'), max_thought_steps=4)
    torch.manual_seed(0)
    model = ctm_transformer_factory({'sync_query', 'ctm_loss'})(c)
    with torch.no_grad():
        for layer in model.sync_queries:
            layer.weight.normal_(std=0.1)
    x, y = batch()
    got = model(x, targets=y)['loss']
    with torch.no_grad():
        logits = torch.stack(model(x, return_all_logits=True)['all_logits'], dim=2)
        expected = ctm_loss(logits, y)['loss']
    assert torch.allclose(got, expected, atol=1e-4)
    got.backward()
    assert model.sync_queries[0].weight.grad.abs().sum() > 0


def test_ctm_plus_final_tick_loss_is_the_mean_of_the_two_and_needs_the_ctm_loss():
    from ctm_transformer.ctm_lm import ctm_loss
    c = replace(config('rdt'), max_thought_steps=4)
    torch.manual_seed(0)
    model = ctm_transformer_factory({'sync_query', 'ctm_loss', 'final_tick_loss'})(c)
    x, y = batch()
    got = model(x, targets=y)['loss']
    with torch.no_grad():
        logits = torch.stack(model(x, return_all_logits=True)['all_logits'], dim=2)
        final = torch.nn.functional.cross_entropy(logits[:, :, -1].reshape(-1, logits.shape[-1]), y.reshape(-1))
        expected = (ctm_loss(logits, y)['loss'] + final) / 2
    assert torch.allclose(got, expected, atol=1e-4)
    with pytest.raises(ValueError):
        ctm_transformer_factory({'final_tick_loss'})(c)


def test_recorded_statistics_cover_every_tick_and_the_selection_shares_sum_to_one():
    c = replace(config('rdt'), max_thought_steps=4)
    torch.manual_seed(0)
    model = ctm_transformer_factory({'sync_query', 'ctm_loss'})(c)
    model.record_stats = True
    x, y = batch()
    model(x, targets=y)['loss'].backward()
    s = model.stats
    assert s['state_rms'].shape == (4,) and s['per_tick_ce'].shape == (4,)
    for k in ('min_loss_tick_share', 'most_certain_tick_share'):
        assert torch.allclose(s[k].sum(), torch.tensor(1.0))


def test_detached_readouts_train_the_recurrence_only_through_the_final_tick():
    c = replace(config('rdt'), max_thought_steps=4)
    x, y = batch()
    models = {}
    for name, objectives in (('detached', {'ctm_loss', 'final_tick_loss', 'detached_readouts'}), ('attached', {'ctm_loss', 'final_tick_loss'}), ('final', set())):
        torch.manual_seed(0)
        models[name] = ctm_transformer_factory({'sync_query'} | objectives)(c)
    for m in models.values():
        m.load_state_dict(models['final'].state_dict())
        with torch.no_grad():
            for layer in m.sync_queries:
                torch.manual_seed(1)
                layer.weight.normal_(std=0.1)
    losses = {k: m(x, targets=y)['loss'] for k, m in models.items()}
    assert torch.allclose(losses['detached'], losses['attached'], atol=1e-5)
    for loss in losses.values():
        loss.backward()
    gd, gf = grads(models['detached']), grads(models['final'])
    for k in gd:
        if k.startswith(('token_embedding', 'prelude', 'core', 'sync_queries', 'state_norm')):
            assert torch.allclose(gd[k], gf[k] / 2, atol=1e-6), k
    coda = [k for k in gd if k.startswith('coda')]
    assert any(not torch.allclose(gd[k], gf[k] / 2, atol=1e-6) for k in coda)
    with pytest.raises(ValueError):
        ctm_transformer_factory({'ctm_loss', 'detached_readouts'})(c)


def test_homeostasis_starts_as_dans_and_moves_thresholds_toward_the_target_rate():
    from ctm_transformer.ctm_transformer import HOMEOSTASIS_RATE, HOMEOSTASIS_TARGET
    model, dans = pair(('sync_query', 'homeostasis'))
    x, y = batch()
    with torch.no_grad():
        assert torch.allclose(model(x)['logits'], dans(x)['logits'], atol=1e-5)
    model.train()
    model(x, targets=y)['loss'].backward()
    rates = [a / c for a, c in zip(model._activity, model._activity_count)]
    model.bio_step(0, 100)
    for i, rate in enumerate(rates):
        assert torch.allclose(model.homeostatic_threshold[i], HOMEOSTASIS_RATE * (rate - HOMEOSTASIS_TARGET), atol=1e-6)
    assert all(a is None for a in model._activity)
    assert 'homeostatic_threshold' in model.state_dict()
    with torch.no_grad():
        assert not torch.allclose(model(x)['logits'], dans(x)['logits'], atol=1e-5)  # the shifted thresholds act


def test_homeostatic_activity_is_counted_once_per_forward_with_checkpointing():
    counts = []
    for checkpointing in (False, True):
        torch.manual_seed(0)
        model = ctm_transformer_factory({'homeostasis'}, checkpointing=checkpointing)(replace(config('rdt'), max_thought_steps=3))
        model.train()
        x, y = batch()
        model(x, targets=y)['loss'].backward()
        counts.append((model._activity_count, [a.clone() for a in model._activity]))
    assert counts[0][0] == counts[1][0] == [3] * len(counts[0][0])
    assert all(torch.allclose(a, b) for a, b in zip(counts[0][1], counts[1][1]))


def test_structural_plasticity_masks_to_the_largest_weights_and_refreshes_on_schedule():
    from ctm_transformer.ctm_transformer import SP_DENSITY
    model, dans = pair(('structural_plasticity',))
    for name in ('gate', 'up', 'down'):
        mask = getattr(model, f'sp_mask_{name}')
        assert abs(mask[0].float().mean().item() - SP_DENSITY) < 0.01
    with torch.no_grad():
        for i, block in enumerate(dans.core):
            for name in ('gate', 'up', 'down'):
                getattr(block, name).weight.mul_(getattr(model, f'sp_mask_{name}')[i])
    x, _ = batch()
    with torch.no_grad():
        assert torch.allclose(model(x)['logits'], dans(x)['logits'], atol=1e-5)
        model.core[0].gate.weight.mul_(-3).add_(1.0)
        before = model.sp_mask_gate.clone()
        model.bio_step(0, 300)  # refreshes every 10 steps of 300: not at step 0
        assert torch.equal(model.sp_mask_gate, before)
        model.bio_step(9, 300)
        assert torch.equal(model.sp_mask_gate[0], model._top_k(model.core[0].gate.weight))


BUDGET_CASES = [None, (), MECHANISMS]  # None: Dans (RecipeRDT); otherwise the CTM Transformer with these mechanisms


def budget_model(mechanisms, checkpointing=False):
    c = replace(config('rdt'), max_thought_steps=4)
    torch.manual_seed(0)
    model = recipe_factory(DANS, checkpointing=checkpointing)(c) if mechanisms is None else ctm_transformer_factory(set(mechanisms), checkpointing=checkpointing)(c)
    if mechanisms:  # open the zero-initialized mechanisms so that they act
        with torch.no_grad():
            for name in ZERO_INIT.values():
                dict(model.named_parameters())[name].normal_(std=0.1)
            for layer in model.sync_queries:
                layer.weight.normal_(std=0.1)
            model.sink_keys.normal_(std=1.0)
    return model


@pytest.mark.parametrize('mechanisms', BUDGET_CASES)
def test_equal_tick_budgets_reproduce_a_fixed_tick_count(mechanisms):
    model = budget_model(mechanisms)
    x, y = batch()
    with torch.no_grad():
        for T in (1, 3):
            a = model(x, max_thought_steps=T, return_all_logits=True)
            b = model(x, tick_budgets=torch.full_like(x, T), return_all_logits=True)
            assert torch.allclose(a['logits'], b['logits'], atol=1e-6)
            assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(a['all_logits'], b['all_logits']))
            assert torch.allclose(model(x, targets=y, max_thought_steps=T)['loss'], model(x, targets=y, tick_budgets=torch.full_like(x, T))['loss'], atol=1e-6)


@pytest.mark.parametrize('mechanisms', BUDGET_CASES)
def test_a_position_is_frozen_after_its_budget(mechanisms):
    """Causal attention: position 0 sees only itself, so with budget 2 its output equals a 2-tick run whatever the
    later positions' budgets; positions before the first lower budget equal the full-budget run."""
    model = budget_model(mechanisms)
    x, _ = batch()
    budgets = torch.full_like(x, 4)
    budgets[:, 0] = 2
    budgets[:, 6:] = 1
    with torch.no_grad():
        mixed = model(x, tick_budgets=budgets)['logits']
        two = model(x, max_thought_steps=2)['logits']
        four = model(x, max_thought_steps=4)['logits']
    assert torch.allclose(mixed[:, 0], two[:, 0], atol=1e-6)
    assert not torch.allclose(mixed[:, 1:6], four[:, 1:6], atol=1e-4)  # they attend to the frozen position 0
    budgets[:, 0] = 4
    with torch.no_grad():
        assert torch.allclose(model(x, tick_budgets=budgets)['logits'][:, :6], four[:, :6], atol=1e-6)


@pytest.mark.parametrize('checkpointing', [False, True])
def test_gradients_flow_only_through_a_positions_active_ticks(checkpointing):
    """The loss on position 0 with budget 1 has the gradient of a 1-tick run, whatever the other budgets."""
    from torch.nn import functional as F
    x, y = batch()
    budgets = torch.full_like(x, 3)
    budgets[:, 0] = 1
    results = []
    for kwargs in ({'tick_budgets': budgets}, {'max_thought_steps': 1}):
        model = budget_model(MECHANISMS, checkpointing)
        logits = model(x, **kwargs)['logits']
        F.cross_entropy(logits[:, 0], y[:, 0].clamp(min=0)).backward()
        results.append({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    assert results[0].keys() <= results[1].keys() | {n for n, g in results[0].items() if g.abs().max() == 0}
    for n, g in results[1].items():
        assert torch.allclose(results[0][n], g, atol=1e-6), n


def test_tick_budgets_are_validated():
    model = budget_model(None)
    x, _ = batch()
    with pytest.raises(ValueError):
        model(x, tick_budgets=torch.zeros_like(x))
    with pytest.raises(ValueError):
        model(x, tick_budgets=torch.ones(1, 2, dtype=torch.long))


def test_nlm_activation_replaces_the_gate_activation_and_needs_neuron_models():
    c = replace(config('rdt'), max_thought_steps=3)
    with pytest.raises(ValueError):
        ctm_transformer_factory({'nlm_activation'})(c)
    torch.manual_seed(0)
    model = ctm_transformer_factory({'neuron_models', 'nlm_activation'})(c)
    x, y = batch()
    loss = model(x, targets=y)['loss']
    loss.backward()
    params = dict(model.named_parameters())
    assert params['nlms.0.first.weight'].grad.abs().sum() > 0
    assert params['nlm_scale'].grad is None or params['nlm_scale'].grad.abs().sum() == 0  # unused when the models are the activation
    with torch.no_grad():  # the SwiGLU gate's silu is gone: changing the neuron models changes the output at nlm_scale 0
        before = model(x)['logits']
        params['nlms.0.first.bias'].add_(0.5)
        assert not torch.allclose(before, model(x)['logits'], atol=1e-4)


def options_pair(options, depth=4, checkpointing=False):
    c = replace(config('rdt'), max_thought_steps=depth)
    torch.manual_seed(0)
    model = ctm_transformer_factory({'sync_query', 'attention_sink'}, checkpointing=checkpointing, options=options)(c)
    dans = recipe_factory(DANS)(c)
    dans.load_state_dict({k: v for k, v in model.state_dict().items() if k in dans.state_dict()})
    return model, dans


QUERY_OPTIONS = [{'query_decay': False}, {'query_order': 'mlp'}, {'query_order': 'mlp', 'query_decay': False}]


@pytest.mark.parametrize('options', QUERY_OPTIONS)
def test_second_review_query_controls_start_as_dans_train_and_checkpoint_exactly(options):
    model, dans = options_pair(options)
    x, y = batch()
    with torch.no_grad():
        assert torch.allclose(model(x)['logits'], dans(x)['logits'], atol=1e-5)
    model(x, targets=y)['loss'].backward()
    assert model.sync_queries[0].weight.grad.abs().sum() > 0
    with torch.no_grad():
        for layer in model.sync_queries:
            layer.weight.normal_(std=0.1)
    plain, checkpointed = options_pair(options), options_pair(options, checkpointing=True)
    for m, _ in (plain, checkpointed):
        with torch.no_grad():
            for layer in m.sync_queries:
                layer.weight.normal_(std=0.1, generator=torch.Generator().manual_seed(1))
    a, b = plain[0](x, targets=y)['loss'], checkpointed[0](x, targets=y)['loss']
    assert torch.allclose(a, b, atol=1e-5)
    a.backward(); b.backward()
    for (n, p), (_, q) in zip(plain[0].named_parameters(), checkpointed[0].named_parameters()):
        assert (p.grad is None) == (q.grad is None), n
        if p.grad is not None:
            assert torch.allclose(p.grad, q.grad, atol=1e-4), n


def test_without_decay_the_query_feature_is_the_current_ticks_alone_and_mlp_is_silu_of_a_projection():
    model, _ = options_pair({'query_decay': False})
    sync = model.sync_action
    z1, z2 = torch.randn(3, model.config.d_model), torch.randn(3, model.config.d_model)
    state = sync.step(sync.step(None, z1), z2)
    assert torch.allclose(sync.read(state), z2[:, sync.left] * z2[:, sync.right], atol=1e-5)
    model, _ = options_pair({'query_order': 'mlp'})
    sync = model.sync_action
    assert torch.allclose(sync.products(z1), torch.nn.functional.silu(z1 @ sync.feature), atol=1e-6)
    state = sync.step(sync.step(None, z1), z2)  # accumulated: alpha / beta is a decayed average over both ticks
    keep = torch.exp(-torch.nn.functional.softplus(sync.rho))
    assert torch.allclose(sync.read(state), (keep * sync.products(z1) + sync.products(z2)) / (keep + 1), atol=1e-5)


def test_dans_with_tick_film_starts_as_dans():
    from scripts.cmm_tasks import build
    torch.manual_seed(0)
    film, _ = build('DansF')
    torch.manual_seed(0)
    dans, _ = build('Dans')
    dans.load_state_dict({k: v for k, v in film.state_dict().items() if k in dans.state_dict()})
    x = torch.randint(0, 40, (2, 12))
    with torch.no_grad():
        assert torch.allclose(film(x, max_thought_steps=5)['logits'], dans(x, max_thought_steps=5)['logits'], atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA autocast')
def test_truncated_backprop_with_checkpointing_trains_under_autocast_without_the_cast_cache():
    """scripts/pretrain.py turns the autocast cast cache off when backprop_steps is set: with it on, the checkpoint's
    recompute of the first gradient tick records different casts and raises CheckpointError (found 2026-12-06)."""
    c = replace(config('rdt'), max_thought_steps=6)
    x, y = (t.cuda() for t in batch())
    torch.manual_seed(0)
    model = ctm_transformer_factory({'sync_query', 'ctm_loss'}, checkpointing=True, backprop_steps=4)(c).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        loss = model(x, targets=y)['loss']
    loss.backward()
    assert model.sync_queries[0].weight.grad is not None
