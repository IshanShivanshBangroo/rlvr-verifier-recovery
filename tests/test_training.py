"""Software fixtures only. These are not trained-model research results."""
from copy import deepcopy
import random

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from rlvr_recovery.training import (
    generate_rollouts, load_checkpoint, save_checkpoint, sequence_policy_loss,
    standardized_advantages, update_from_rollouts, _response_logprobs, frozen_parameters_digest,
)


def tiny_model():
    torch.manual_seed(64)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=19, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=64, attention_dropout=0.0, eos_token_id=2,
        pad_token_id=0, bos_token_id=1,
    ))


def fixture_rows():
    return [
        {"prompt_index": 0, "sample_index": 0, "input_ids": [1, 5, 3], "response_ids": [6, 2], "response_mask": [1, 1]},
        {"prompt_index": 0, "sample_index": 1, "input_ids": [1, 5, 3], "response_ids": [8, 9, 2], "response_mask": [1, 1, 1]},
        {"prompt_index": 1, "sample_index": 0, "input_ids": [1, 7], "response_ids": [5, 2], "response_mask": [1, 1]},
        {"prompt_index": 1, "sample_index": 1, "input_ids": [1, 7], "response_ids": [6, 2], "response_mask": [1, 1]},
    ]


def test_standardization_uses_sample_sd_and_constant_zero():
    rewards = torch.tensor([[0., 1.], [1., 1.]])
    got = standardized_advantages(rewards)
    expected = .5 / ((.5)**.5 + 1e-4)
    torch.testing.assert_close(got[0], torch.tensor([-expected, expected]))
    assert torch.equal(got[1], torch.zeros(2))
    assert torch.equal(got.sum(1), torch.zeros(2))


@pytest.mark.parametrize("rewards", [torch.ones(2), torch.ones(2, 1), torch.tensor([[0., float('nan')]])])
def test_invalid_reward_groups_rejected(rewards):
    with pytest.raises(ValueError):
        standardized_advantages(rewards)


def test_loss_is_response_mean_then_batch_mean_and_ignores_padding():
    lp = torch.tensor([[-1., -3., float('nan')], [-2., -2., -2.]], requires_grad=True)
    mask = torch.tensor([[1., 1., 0.], [1., 1., 1.]])
    loss = sequence_policy_loss(lp, mask, torch.tensor([2., -1.]))
    assert loss.item() == 1.
    loss.backward()
    assert lp.grad[0, 2] == 0
    torch.testing.assert_close(lp.grad[0, :2], torch.tensor([-.5, -.5]))


def test_causal_response_logprobs_match_direct_computation():
    model = tiny_model().eval()
    rows = fixture_rows()[:2]
    actual, mask = _response_logprobs(model, rows)
    for i, row in enumerate(rows):
        ids = torch.tensor([row['input_ids'] + row['response_ids']])
        logits = model(ids).logits[0]
        start = len(row['input_ids']) - 1
        expected = logits[start:start+len(row['response_ids'])].log_softmax(-1).gather(
            -1, torch.tensor(row['response_ids'])[:, None]).squeeze(-1)
        torch.testing.assert_close(actual[i, :len(expected)], expected, atol=1e-6, rtol=1e-6)
        assert mask[i].sum() == len(expected)


def test_microbatch_gradient_matches_full_batch_update():
    a = tiny_model()
    b = deepcopy(a)
    oa = torch.optim.SGD(a.parameters(), lr=.01)
    ob = torch.optim.SGD(b.parameters(), lr=.01)
    ra = update_from_rollouts(a, fixture_rows(), [1., 0., 0., 1.], oa, microbatch_size=1)
    rb = update_from_rollouts(b, fixture_rows(), [1., 0., 0., 1.], ob, microbatch_size=4)
    assert ra['optimizer_updated'] and rb['optimizer_updated']
    assert abs(ra['loss'] - rb['loss']) < 1e-6
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa, pb, atol=1e-7, rtol=1e-6)


def test_constant_rewards_do_not_move_adam_momentum_or_scheduler():
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.9)
    update_from_rollouts(model, fixture_rows(), [0., 1., 1., 0.], optimizer, scheduler=scheduler)
    before = deepcopy(model.state_dict())
    sched_before = deepcopy(scheduler.state_dict())
    opt_before = deepcopy(optimizer.state_dict())
    metrics = update_from_rollouts(model, fixture_rows(), [1., 1., 0., 0.], optimizer, scheduler=scheduler)
    assert not metrics['optimizer_updated']
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])
    assert scheduler.state_dict() == sched_before
    for k, v in optimizer.state_dict()['state'].items():
        for name, value in v.items():
            assert torch.equal(value, opt_before['state'][k][name])


def test_nonfinite_reward_refuses_parameter_update():
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError):
        update_from_rollouts(model, fixture_rows(), [0., float('inf'), 1., 0.], optimizer)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])


def test_duplicate_sample_identity_rejected():
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters())
    rows = fixture_rows()
    rows[1]['sample_index'] = rows[0]['sample_index']
    with pytest.raises(ValueError, match='Duplicate'):
        update_from_rollouts(model, rows, [0., 1., 0., 1.], optimizer)


def test_mixed_prompt_tokens_cannot_be_combined_as_one_group():
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters())
    rows = fixture_rows()
    rows[1]['input_ids'] = [1, 8, 3]
    with pytest.raises(ValueError, match='different prompt'):
        update_from_rollouts(model, rows, [0., 1., 0., 1.], optimizer)


def test_checkpoint_refuses_uncommitted_accumulated_gradients(tmp_path):
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters())
    ids = torch.tensor([[1, 3, 5, 2]])
    model(input_ids=ids, labels=ids).loss.backward()
    with pytest.raises(ValueError, match='optimizer boundaries'):
        save_checkpoint(tmp_path/'bad.pt', model, optimizer)
    assert not (tmp_path/'bad.pt').exists()


def _random_update(model, optimizer, scheduler):
    rows = fixture_rows()
    # Each RNG influences the next update, so a missing restoration changes it.
    rows[0]['response_ids'][0] = 3 + random.randrange(5)
    rows[1]['response_ids'][0] = 3 + int(np.random.randint(5))
    rows[2]['response_ids'][0] = 3 + int(torch.randint(5, (1,)))
    return update_from_rollouts(model, rows, [0., 1., 1., 0.], optimizer, scheduler=scheduler)


def test_resume_matches_uninterrupted_after_nonzero_adam_state(tmp_path):
    random.seed(17); np.random.seed(18); torch.manual_seed(19)
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.93)
    _random_update(model, optimizer, scheduler)
    assert any(torch.count_nonzero(s['exp_avg']) for s in optimizer.state.values())
    record = save_checkpoint(tmp_path/'state.pt', model, optimizer, scheduler=scheduler,
                             data_cursor=2, optimizer_step=1, extra={'seed': 17})
    expected_metrics = _random_update(model, optimizer, scheduler)
    expected_model = deepcopy(model.state_dict())
    expected_opt = deepcopy(optimizer.state_dict())
    expected_sched = deepcopy(scheduler.state_dict())
    for _ in range(5):
        random.random(); np.random.random(); torch.rand(1)
    restored = load_checkpoint(tmp_path/'state.pt', model, optimizer, scheduler=scheduler,
                               expected_sha256=record['sha256'])
    assert restored == {'data_cursor': 2, 'optimizer_step': 1, 'extra': {'seed': 17}}
    actual_metrics = _random_update(model, optimizer, scheduler)
    assert actual_metrics == expected_metrics
    for k, v in model.state_dict().items():
        assert torch.equal(v, expected_model[k])
    assert scheduler.state_dict() == expected_sched
    for k, values in optimizer.state_dict()['state'].items():
        for key, value in values.items():
            assert torch.equal(value, expected_opt['state'][k][key])


def test_checkpoint_digest_and_scheduler_mismatch_rejected(tmp_path):
    model = tiny_model(); optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(tmp_path/'state.pt', model, optimizer)
    with pytest.raises(ValueError, match='SHA-256'):
        load_checkpoint(tmp_path/'state.pt', model, optimizer, expected_sha256='0'*64)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.9)
    with pytest.raises(ValueError, match='Scheduler'):
        load_checkpoint(tmp_path/'state.pt', model, optimizer, scheduler=scheduler)


class FixtureTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    bos_token_id = 1
    def __call__(self, prompt, **kwargs):
        return {'input_ids': torch.tensor([[1, 3, 5]]), 'attention_mask': torch.ones((1, 3), dtype=torch.long)}
    def decode(self, ids, **kwargs):
        return ' '.join(map(str, [x for x in ids if x not in [0, 2]]))


class FixtureGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.weight = torch.nn.Parameter(torch.zeros(1))
        self.generation_config = type('Config', (), {'eos_token_id': [2, 18]})()
    def generate(self, input_ids, attention_mask, generation_config, num_return_sequences):
        assert generation_config.temperature == 1.0
        assert generation_config.top_p == 1.0
        assert generation_config.top_k == 0
        suffixes = [[7, 2, 0, 0], [8, 9, 10, 11], [7, 18, 0, 0]][:num_return_sequences]
        return torch.tensor([input_ids[0].tolist() + suffix for suffix in suffixes])


def test_generation_includes_first_eos_and_excludes_padding():
    rows = generate_rollouts(FixtureGenerator(), FixtureTokenizer(), ['fixture'],
                              group_size=3, max_new_tokens=4, generation_batch_size=3)
    assert rows[0]['response_ids'] == [7, 2]
    assert rows[0]['response_mask'] == [1, 1]
    assert not rows[0]['truncated']
    assert rows[1]['response_ids'] == [8, 9, 10, 11]
    assert rows[1]['truncated']
    assert rows[2]['response_ids'] == [7, 18]
    assert not rows[2]['truncated']
    assert [r['sample_index'] for r in rows] == [0, 1, 2]


def tiny_adapter():
    from peft import LoraConfig, get_peft_model
    model = tiny_model()
    # These are fixture identifiers, not a claimed external checkpoint revision.
    model.config._name_or_path = 'fixture/TinyLlama'
    model.config._commit_hash = 'a' * 40
    return get_peft_model(model, LoraConfig(
        r=2, lora_alpha=4, lora_dropout=0.0, target_modules=['q_proj', 'v_proj'],
        task_type='CAUSAL_LM',
    ))


def test_compact_lora_resume_exactly_reconstructs_full_effective_policy(tmp_path):
    random.seed(17); np.random.seed(18)
    model = tiny_adapter()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.93)
    original_frozen = frozen_parameters_digest(model)
    _random_update(model, optimizer, scheduler)
    record = save_checkpoint(tmp_path/'compact.pt', model, optimizer, scheduler=scheduler,
                             data_cursor=2, optimizer_step=1, compact=True)
    assert record['model_format'] == 'compact_lora'
    saved = torch.load(tmp_path/'compact.pt', weights_only=False)
    assert 'model.embed_tokens.weight' not in saved['model']['trainable_parameters']
    assert all('lora_' in name for name in saved['model']['trainable_parameters'])
    expected_metrics = _random_update(model, optimizer, scheduler)
    expected_model = deepcopy(model.state_dict())
    expected_opt = deepcopy(optimizer.state_dict())
    restored_model = tiny_adapter()
    restored_opt = torch.optim.AdamW([p for p in restored_model.parameters() if p.requires_grad], lr=.001)
    restored_sched = torch.optim.lr_scheduler.ExponentialLR(restored_opt, gamma=.93)
    metadata = load_checkpoint(tmp_path/'compact.pt', restored_model, restored_opt,
                               scheduler=restored_sched, expected_sha256=record['sha256'])
    assert metadata['data_cursor'] == 2 and metadata['optimizer_step'] == 1
    got = _random_update(restored_model, restored_opt, restored_sched)
    assert got == expected_metrics
    assert frozen_parameters_digest(restored_model) == original_frozen
    for key, value in restored_model.state_dict().items():
        assert torch.equal(value, expected_model[key])
    for key, values in restored_opt.state_dict()['state'].items():
        for name, value in values.items():
            assert torch.equal(value, expected_opt['state'][key][name])


@pytest.mark.parametrize('change,match', [
    ('frozen_weight', 'frozen base SHA-256'),
    ('revision', 'base revision'),
    ('trainability', 'trainable parameter set'),
])
def test_compact_rejects_nonmatching_base_before_restoring(tmp_path, change, match):
    model = tiny_adapter()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    save_checkpoint(tmp_path/'compact.pt', model, optimizer, compact=True)
    if change == 'frozen_weight':
        with torch.no_grad():
            next(p for p in model.parameters() if not p.requires_grad).reshape(-1)[0] += 1.
    elif change == 'revision':
        model.config._commit_hash = 'b' * 40
    else:
        next(p for p in model.parameters() if p.requires_grad).requires_grad_(False)
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError, match=match):
        load_checkpoint(tmp_path/'compact.pt', model, optimizer)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_compact_refuses_missing_immutable_revision(tmp_path):
    model = tiny_adapter()
    model.config._commit_hash = None
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError, match='immutable base'):
        save_checkpoint(tmp_path/'compact.pt', model, optimizer, compact=True)
    assert not (tmp_path/'compact.pt').exists()


def test_default_load_deserializes_on_cpu(tmp_path, monkeypatch):
    model = tiny_model(); optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(tmp_path/'state.pt', model, optimizer)
    real_load = torch.load
    seen = []
    def observed_load(*args, **kwargs):
        seen.append(kwargs.get('map_location'))
        return real_load(*args, **kwargs)
    monkeypatch.setattr(torch, 'load', observed_load)
    load_checkpoint(tmp_path/'state.pt', model, optimizer)
    assert seen == ['cpu']


def test_checkpointed_lora_update_matches_uncheckpointed_update():
    left = tiny_adapter()
    right = deepcopy(left)
    right.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    checkpoint_calls = []
    for module in right.modules():
        if getattr(module, 'gradient_checkpointing', False) and hasattr(module, '_gradient_checkpointing_func'):
            original = module._gradient_checkpointing_func
            def counted(*args, _original=original, **kwargs):
                checkpoint_calls.append(1)
                return _original(*args, **kwargs)
            module._gradient_checkpointing_func = counted
    ol = torch.optim.SGD([p for p in left.parameters() if p.requires_grad], lr=.01)
    oright = torch.optim.SGD([p for p in right.parameters() if p.requires_grad], lr=.01)
    a = update_from_rollouts(left, fixture_rows(), [1., 0., 0., 1.], ol, microbatch_size=2)
    b = update_from_rollouts(right, fixture_rows(), [1., 0., 0., 1.], oright, microbatch_size=2)
    assert a['optimizer_updated'] and b['optimizer_updated']
    assert checkpoint_calls, 'The test must exercise the actual checkpoint wrapper'
    assert abs(a['loss'] - b['loss']) < 1e-7
    assert abs(a['grad_norm'] - b['grad_norm']) < 1e-7
    for name, value in left.state_dict().items():
        torch.testing.assert_close(value, right.state_dict()[name], atol=1e-7, rtol=1e-6)


class VariableLengthTokenizer(FixtureTokenizer):
    prompts = {'short': [1, 5], 'long': [1, 4, 3, 8, 6],
               'eos_last': [1, 3, 7], 'eos_first': [1, 8], 'alternate_eos': [1, 4, 9]}
    def __call__(self, prompt, **kwargs):
        ids = torch.tensor([self.prompts[prompt]])
        return {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}


@pytest.mark.parametrize('horizon', [1, 4])
def test_greedy_batched_matches_serial_real_architecture_variable_lengths(horizon):
    model = tiny_model().eval()
    tokenizer = VariableLengthTokenizer()
    prompts = list(tokenizer.prompts)
    serial = generate_rollouts(model, tokenizer, prompts, group_size=1,
        max_new_tokens=horizon, generation_batch_size=1, do_sample=False)
    batched = generate_rollouts(model, tokenizer, prompts, group_size=1,
        max_new_tokens=horizon, generation_batch_size=3, do_sample=False)
    assert batched == serial
    assert [row['prompt_index'] for row in batched] == list(range(len(prompts)))
    assert [row['input_ids'] for row in batched] == [tokenizer.prompts[p] for p in prompts]


class BatchedGreedyFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.generation_config = type('Config', (), {'eos_token_id': [2, 18]})()
        self.call_sizes = []
    def generate(self, input_ids, attention_mask, generation_config, num_return_sequences):
        assert not generation_config.do_sample and num_return_sequences == 1
        self.call_sizes.append(input_ids.shape[0])
        suffixes = {5: [7, 2, 0, 0], 6: [8, 9, 10, 11], 7: [9, 10, 11, 2],
                    8: [2, 0, 0, 0], 9: [7, 18, 0, 0]}
        results = []
        for row, mask in zip(input_ids, attention_mask):
            count = int(mask.sum())
            assert torch.all(mask[-count:] == 1)
            assert torch.all(mask[:-count] == 0)
            assert torch.all(row[:-count] == generation_config.pad_token_id)
            results.append(row.tolist() + suffixes[int(row[-1])])
        return torch.tensor(results)


def test_greedy_batches_have_correct_left_padding_mapping_and_eos_boundaries():
    model = BatchedGreedyFixture()
    tokenizer = VariableLengthTokenizer()
    rows = generate_rollouts(model, tokenizer, list(tokenizer.prompts), group_size=1,
        max_new_tokens=4, generation_batch_size=2, do_sample=False)
    assert model.call_sizes == [2, 2, 1]
    assert [row['prompt_index'] for row in rows] == [0, 1, 2, 3, 4]
    assert [row['response_ids'] for row in rows] == [[7, 2], [8, 9, 10, 11],
                                                   [9, 10, 11, 2], [2], [7, 18]]
    assert [row['truncated'] for row in rows] == [False, True, False, False, False]
    assert all(row['sample_index'] == 0 for row in rows)
    assert all(row['response_mask'] == [1] * row['generated_tokens'] for row in rows)
    assert model.training  # Restore the caller's original mode.
