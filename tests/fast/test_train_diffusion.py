"""train_diffusion.py trains every trainer group on each rollout in declared order, handing each the earlier
outputs, then releases the rollout.

With --offload-train a group saves and sleeps right after its train, before the next group wakes.

Under --dmd2-backward-simulation trainer the actor first simulates the student on the rollout, and every group then
receives that simulation next to the earlier groups' outputs; with --offload-train the actor sleeps after it.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

import train_diffusion


class _Ref:
    def __init__(self, role, rollout_id):
        self.role = role
        self.rollout_id = rollout_id


class _Remote:
    def __init__(self, fn):
        self.remote = fn


class _FakeRolloutManager:
    def __init__(self, events):
        self.generate = _Remote(lambda rollout_id: ("rollout_data", rollout_id))
        self.release = _Remote(lambda rollout_id: events.append(("release", rollout_id)))
        self.dispose = _Remote(lambda: None)


class _FakeTrainGroup:
    def __init__(self, role, events):
        self._role = role
        self._events = events

    def async_simulate(self, rollout_id, rollout_data_ref):
        self._events.append(("simulate_start", self._role, rollout_id, rollout_data_ref))
        return [_Ref("simulation", rollout_id)]

    def async_train(self, rollout_id, rollout_data_ref, external_data):
        received = {role: [(ref.role, ref.rollout_id) for ref in refs] for role, refs in external_data.items()}
        self._events.append(("train_start", self._role, rollout_id, rollout_data_ref, received))
        return [_Ref(self._role, rollout_id)]

    def save_model(self, rollout_id, force_sync=False):
        self._events.append(("save_model", self._role, rollout_id))

    def offload(self):
        self._events.append(("offload", self._role))

    def clear_memory(self):
        self._events.append(("clear_memory", self._role))

    def update_weights(self):
        self._events.append(("update_weights", self._role))


def _fake_ray_get(events):
    def get(ref):
        if isinstance(ref, list):
            return [get(r) for r in ref]
        if isinstance(ref, _Ref):
            events.append(("train_done", ref.role, ref.rollout_id))
        return ref

    return get


def _train(monkeypatch, roles, **args):
    events = []
    monkeypatch.setattr(train_diffusion, "configure_logger", lambda: None)
    monkeypatch.setattr(train_diffusion, "init_tracking", lambda args: None)
    monkeypatch.setattr(train_diffusion, "create_placement_groups", lambda args: {"rollout": None})
    monkeypatch.setattr(
        train_diffusion, "create_rollout_manager", lambda args, pg: (_FakeRolloutManager(events), None)
    )
    monkeypatch.setattr(
        train_diffusion,
        "create_training_models",
        lambda args, pgs, rollout_manager: {role: _FakeTrainGroup(role, events) for role in roles},
    )
    monkeypatch.setattr(train_diffusion.ray, "get", _fake_ray_get(events))
    defaults = dict(
        start_rollout_id=0,
        num_rollout=2,
        offload_rollout=False,
        eval_interval=None,
        save_interval=1,
        rollout_global_dataset=False,
        dmd2_backward_simulation="engine",
        debug_rollout_only=False,
    )
    train_diffusion.train(Namespace(**{**defaults, **args}))
    return events


def _expected(roles, offload_train, simulation):
    expected = [("update_weights", "actor")]
    for rollout_id in range(2):
        received = {}
        if simulation:
            expected += [
                ("simulate_start", "actor", rollout_id, ("rollout_data", rollout_id)),
                ("train_done", "simulation", rollout_id),
            ]
            if offload_train:
                expected += [("offload", "actor")]
            received["simulation"] = [("simulation", rollout_id)]
        for role in roles:
            expected += [
                ("train_start", role, rollout_id, ("rollout_data", rollout_id), dict(received)),
                ("train_done", role, rollout_id),
                ("save_model", role, rollout_id),
            ]
            if offload_train:
                expected += [("offload", role)]
            received[role] = [(role, rollout_id)]
        expected += [("release", rollout_id)]
        if not offload_train:
            expected += [("clear_memory", role) for role in roles]
        expected += [("update_weights", "actor")]
    return expected


@pytest.mark.parametrize(("roles", "loss_type"), [(["actor"], "nft"), (["critic", "actor"], "dmd2")])
@pytest.mark.parametrize("offload_train", [True, False])
def test_every_trainer_group_trains_each_rollout_in_order(monkeypatch, roles, loss_type, offload_train):
    events = _train(monkeypatch, roles, loss_type=loss_type, offload_train=offload_train)

    assert events == _expected(roles, offload_train, simulation=False)


@pytest.mark.parametrize("offload_train", [True, False])
def test_the_actor_simulates_the_student_before_every_group_trains(monkeypatch, offload_train):
    roles = ["critic", "actor"]
    events = _train(
        monkeypatch, roles, loss_type="dmd2", offload_train=offload_train, dmd2_backward_simulation="trainer"
    )

    assert events == _expected(roles, offload_train, simulation=True)


def test_debug_rollout_only_skips_actor_simulation(monkeypatch):
    roles = ["critic", "actor"]
    events = _train(
        monkeypatch,
        roles,
        loss_type="dmd2",
        offload_train=False,
        dmd2_backward_simulation="trainer",
        debug_rollout_only=True,
    )

    assert events == _expected(roles, offload_train=False, simulation=False)
