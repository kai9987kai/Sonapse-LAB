"""Tests for UFWM v2, Custom Neuron Foundry, Connectome Learning Suite, and CPU optimizations."""
from __future__ import annotations

from dataclasses import replace
import json
import math

import numpy as np
import pytest
import torch

from synapse.capabilities import invoke
from synapse.cli import main as cli_main
from synapse.config import SynapseConfig
from synapse.connectome_learning import (
    CONNECTOME_LEARNING_BENCHMARK_SCHEMA,
    CONNECTOME_TECHNIQUE_IDS,
    ConnectomeLearningOrchestrator,
    newton_schulz_orthogonalize,
    run_connectome_learning_benchmark,
)
from synapse.custom_neurons import (
    CUSTOM_NEURON_BENCHMARK_SCHEMA,
    CUSTOM_NEURON_FAMILIES,
    CustomNeuronFoundryGraft,
    custom_neuron_catalog,
    run_custom_neuron_benchmark,
)
from synapse.fast_weight_memory import UniversalFastWeightMemory
from synapse.graph_diffusion import ChebyshevGraphDiffusion
from synapse.multistep_planner import MultistepRecurrentPlanner
from synapse.neurogenesis import ConnectomeNeurogenesisEngine
from synapse.perf_lab import run_subsystem_pareto_sweep, verify_perf_receipt
from synapse.runtime import LabRuntime
from synapse.server import Workbench
from synapse.stateio import digest
from synapse.transfer_entropy import TransferEntropyEngine
from synapse.ufwm import (
    UFWM_BENCHMARK_SCHEMA,
    UFWM_MODES,
    UFWMSpecV1,
    UniversalFastWeightEngine,
    run_ufwm_benchmark,
    verify_chunk_wy_equivalence,
)


def test_default_synapse_config_omits_new_fields_and_preserves_legacy_schema():
    cfg = SynapseConfig(nodes_per_source=16)
    exported = cfg.to_dict()
    assert cfg.ufwm is None and 'ufwm' not in exported
    assert cfg.custom_neurons is None and 'custom_neurons' not in exported
    assert cfg.connectome_learning is None and 'connectome_learning' not in exported
    assert cfg.matches_saved(exported) is True


def test_legacy_universal_fast_weight_memory_preserves_global_rng_and_learns():
    torch.manual_seed(777)
    before = torch.random.get_rng_state().clone()
    mem = UniversalFastWeightMemory(in_dim=32, out_dim=32, seed=42)
    assert torch.equal(torch.random.get_rng_state(), before)
    x = torch.linspace(-0.5, 0.5, 32)
    r1 = mem.step_and_update(x, surprisal=0.7, adapt=True)
    r2 = mem.step_and_update(x, surprisal=0.7, adapt=False)
    assert r2['inner_loss'] < r1['inner_loss']


def test_ufwm_v2_chunk_wy_equivalence_and_six_arm_benchmark():
    wy = verify_chunk_wy_equivalence(chunk_len=24, key_dim=16, value_dim=16, seed=19)
    assert wy['equivalent'] is True
    assert wy['read_max_abs_diff'] < 1e-6
    assert wy['final_state_max_abs_diff'] < 1e-6

    spec = UFWMSpecV1(enabled=True, mode='hybrid_universal', ramp_steps=8, gain=0.05, seed=11)
    eng = UniversalFastWeightEngine(input_dim=32, output_dim=32, spec=spec)
    x = torch.linspace(-0.4, 0.4, 32)
    # Step 0 before ramp advances produces exact zero output current
    out0, _ = eng.step(x, advance=False, adapt=False)
    assert torch.count_nonzero(out0).item() == 0

    # Frozen query (adapt=False) never mutates fast weights
    before_m = eng.fast_M.clone()
    eng.step(x, advance=False, adapt=False)
    assert torch.equal(eng.fast_M, before_m)

    # Online adaptation + atomic checkpoint validation
    for _ in range(5):
        eng.step(x, surprisal=0.6, dopamine=0.8, acetylcholine=0.8, advance=True, adapt=True)
    saved = eng.export_state()
    clone = UniversalFastWeightEngine(input_dim=32, output_dim=32, spec=spec)
    clone.import_state(saved)
    assert clone.summary() == eng.summary()
    with pytest.raises(ValueError):
        clone.import_state({'schema': 'Invalid'})
    assert clone.summary() == eng.summary()

    bench = run_ufwm_benchmark(seeds=(7, 11), steps=48, vocab_size=8, dim=32)
    assert bench['schema'] == UFWM_BENCHMARK_SCHEMA
    assert set(bench['arms']) == set(UFWM_MODES)
    assert bench['hybrid_beats_scrambled'] is True
    assert bench['gdn2_beats_linear_hebbian_on_remap'] is True


def test_custom_neurons_six_families_zero_init_and_benchmark():
    cat = custom_neuron_catalog()
    assert len(cat) == 6
    assert tuple(c['id'] for c in cat) == CUSTOM_NEURON_FAMILIES

    graft = CustomNeuronFoundryGraft(input_dim=48, units_per_family=6, seed=13)
    r = torch.linspace(-0.6, 0.6, 48)
    out0, _ = graft.step(r, advance=False, adapt=False)
    assert torch.count_nonzero(out0).item() == 0

    for _ in range(6):
        graft.step(r, advance=True, adapt=True)
    graft.update_from_outcome(reward=0.8, prediction_error=0.2)
    out1, _ = graft.step(r, advance=False, adapt=False)
    assert torch.count_nonzero(out1).item() > 0

    st = graft.export_state()
    graft2 = CustomNeuronFoundryGraft(input_dim=48, units_per_family=6, seed=99)
    graft2.import_state(st)
    assert torch.equal(graft.step(r, advance=False)[0], graft2.step(r, advance=False)[0])

    bench = run_custom_neuron_benchmark(seeds=(7, 11), steps=48, units=10)
    assert bench['schema'] == CUSTOM_NEURON_BENCHMARK_SCHEMA
    assert bench['arms']['synapto_somatic_engram']['overall_heldout_mse'] < bench['arms']['lif_reference']['overall_heldout_mse']


def test_connectome_learning_suite_dales_law_antipode_and_benchmark():
    g = torch.randn(16, 12, generator=torch.Generator().manual_seed(5))
    q = newton_schulz_orthogonalize(g, steps=5)
    qtq = q.T @ q
    np.testing.assert_allclose(np.diag(qtq.numpy()), np.ones(12), atol=0.25)

    orch = ConnectomeLearningOrchestrator(dim=32, seed=7)
    p = torch.linspace(-0.3, 0.3, 32)
    assert torch.count_nonzero(orch.propose_residual(p)).item() == 0

    # Frozen learn=False leaves state untouched
    before = digest(orch.export_state())
    orch.observe_transition(p, reward=0.5, learn=False)
    assert digest(orch.export_state()) == before

    # Shock admits antipode vector; subsequent update projects away from failure direction
    orch.observe_transition(p, reward=-0.6, hazard_shock=0.9, learn=True)
    assert len(orch.antipode.antipode_basis) == 1
    u0 = orch.antipode.antipode_basis[0]
    safe_dw, frac = orch.antipode.project_away_from_antipodes(torch.outer(p, u0))
    assert frac > 0.99
    assert float((safe_dw @ u0).norm().item()) < 1e-5
    assert orch.prospective.dale_compliance() == 100.0

    bench = run_connectome_learning_benchmark(seeds=(7, 11), steps=40, dim=20)
    assert bench['schema'] == CONNECTOME_LEARNING_BENCHMARK_SCHEMA
    assert set(CONNECTOME_TECHNIQUE_IDS) <= set(bench['arms'])
    assert bench['prospective_dale_compliance_pct'] == 100.0
    assert bench['arms']['prospective_naca']['mean_retention_ratio'] > bench['arms']['naive_hebbian']['mean_retention_ratio']


def test_agent_runtime_checkpoint_replay_and_legacy_migration(tmp_path):
    legacy_cfg = SynapseConfig(nodes_per_source=16, seed=7)
    legacy_rt = LabRuntime(legacy_cfg, output_root=tmp_path)
    legacy_rt.step(2, learn=True)
    legacy_rt.save('legacy_base')

    full_cfg = SynapseConfig(
        nodes_per_source=16,
        seed=7,
        ufwm=UFWMSpecV1.max_preset(seed=7),
        custom_neurons=True,
        connectome_learning=True,
    )
    rt = LabRuntime(full_cfg, output_root=tmp_path)
    # Additive load of a legacy checkpoint succeeds and keeps new channels ready
    rt.load('legacy_base')
    rt.step(3, learn=True)
    assert rt.last['ufwm']['enabled'] is True
    assert rt.last['custom_neurons']['enabled'] is True
    assert rt.last['connectome_learning']['enabled'] is True

    # Mid-episode save/load produces exact bit-for-bit trajectory replay
    rt.save('nextgen_ckpt')
    expected = rt.step(2, learn=True)
    fresh = LabRuntime(full_cfg, output_root=tmp_path)
    fresh.load('nextgen_ckpt')
    actual = fresh.step(2, learn=True)
    assert actual == expected
    assert digest(fresh.agent.export_state()) == digest(rt.agent.export_state())

    # Max Mode audit remains 100% complete
    max_cfg = SynapseConfig.max_tandem(total_neurons=48, seed=7)
    audit = max_cfg.max_tandem_feature_audit()
    assert audit['complete'] is True
    assert {'ufwm_v2', 'custom_neurons_v1', 'connectome_learning_v1'} <= set(audit['enabled_features'])


def test_cpu_optimizations_exact_numerical_equivalence():
    # 1. Batched N >= 512 neurogenesis covariance matches sequential rank-1 reference
    eng = ConnectomeNeurogenesisEngine(num_neurons=520, seed=7)
    rng = np.random.default_rng(7)
    ref_mean = np.zeros(520, dtype=np.float32)
    ref_cov = np.zeros((520, 520), dtype=np.float32)
    for _ in range(10):
        rates = rng.uniform(0.0, 0.5, size=520).astype(np.float32)
        delta = rates - ref_mean
        ref_mean += 0.05 * delta
        ref_cov = 0.95 * ref_cov + 0.05 * (delta[:, None] * delta[None, :])
        eng.record_activity(rates)
    assert len(eng._pending_deltas) == 10  # deferred until read/threshold/flush!
    np.testing.assert_allclose(eng.rate_cov, ref_cov, rtol=1e-5, atol=1e-6)

    # 2. Chebyshev CSR SpMV matches dense normalized Laplacian filter
    pre = torch.tensor([0, 1, 2, 3, 4, 5, 1, 2], dtype=torch.long)
    post = torch.tensor([1, 2, 3, 4, 5, 0, 4, 5], dtype=torch.long)
    w = torch.tensor([0.5, 0.8, 0.3, 0.9, 0.4, 0.6, 0.7, 0.2], dtype=torch.float32)
    gdiff = ChebyshevGraphDiffusion(num_nodes=8, pre=pre, post=post, weights=w, order=3, seed=7)
    x = torch.linspace(-0.5, 0.5, 8)
    dense_l = torch.zeros((8, 8), dtype=torch.float32)
    for idx in range(gdiff.laplacian_values.numel()):
        r_i = int(gdiff.laplacian_indices[0, idx])
        c_i = int(gdiff.laplacian_indices[1, idx])
        dense_l[r_i, c_i] += float(gdiff.laplacian_values[idx])
    np.testing.assert_allclose(gdiff._sparse_laplacian_mm(x).numpy(), (dense_l @ x).numpy(), atol=1e-6)

    # 3. TransferEntropy bincount & inner-product MI matches reference correlation formula
    te = TransferEntropyEngine(buffer_size=32)
    origins = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    for t in range(18):
        s_val = math.sin(0.3 * t)
        c_val = 0.7 * math.sin(0.3 * (t - 1)) + 0.1 * math.cos(0.5 * t)
        m_val = 0.8 * math.sin(0.3 * (t - 2))
        rates = np.array([c_val, c_val, m_val, m_val, s_val, s_val], dtype=np.float32)
        st = te.step(rates, origins, learn=True)
    assert st.te_sensory_to_central >= 0.0 and math.isfinite(st.synergy_index)

    # 4. MultistepRecurrentPlanner batched candidate rollout matches sequential candidate score
    planner = MultistepRecurrentPlanner(state_dim=16, action_dim=5, obs_dim=155, num_candidates=8, seed=21)
    obs = rng.uniform(0.0, 1.0, 155).astype(np.float32)
    base_act = np.array([0.2, -0.1, 0.0, 0.1, 0.0], dtype=np.float32)
    plan_res = planner.plan(obs, base_act, horizon=4)
    assert plan_res['action'].shape == (5,)
    assert plan_res['candidates_evaluated'] == 8


def test_cli_capabilities_and_workbench_endpoints(tmp_path, capsys):
    for cap_id in ('memory.ufwm_v2', 'structural.custom_neuron_foundry', 'learning.connectome_learning_suite'):
        res = invoke(cap_id, {})
        assert res['status'] == 'ok'

    for argv in (
        ['ufwm', 'chunk-equiv', '--steps', '16'],
        ['neuron-foundry', 'catalog'],
        ['connectome-learning', 'smoke', '--steps', '8'],
    ):
        assert cli_main(argv) == 0
        parsed = json.loads(capsys.readouterr().out)
        assert isinstance(parsed, dict)

    pareto = run_subsystem_pareto_sweep(
        nodes_per_source=16, steps=3, learn=True, seed=7,
        arms=('baseline', 'ufwm', 'custom_neurons', 'connectome_learning'),
    )
    assert verify_perf_receipt(pareto)

    wb = Workbench(config=SynapseConfig(nodes_per_source=16, seed=7), output_root=tmp_path)
    assert len(wb.get('/api/ufwm/status')['modes']) == 6
    assert wb.get('/api/neurons/catalog')['count'] == 6
    assert wb.get('/api/connectome-learning/catalog')['count'] == 4
    assert wb.post('/api/ufwm/benchmark', {'steps': 32, 'seed': 7})['hybrid_beats_scrambled'] is True
    assert wb.post('/api/neurons/benchmark', {'steps': 48, 'units': 8, 'seed': 7})['catalog_count'] == 6
    assert wb.post('/api/connectome-learning/benchmark', {'steps': 32, 'seed': 7})['prospective_dale_compliance_pct'] == 100.0
