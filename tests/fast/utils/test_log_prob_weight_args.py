"""--diffusion-log-prob-weight: the scored streams' weights in the Flow-GRPO ratio, resolved once into args.

    unset                                          --> None (each stream's share of the elements)
    one value, or one per scored stream            --> a weight per scored stream, as typed
    naming an ode stream, leaving a scored one out --> rejected
    a loss without the Flow-GRPO formula (nft)     --> rejected
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.utils.arguments import parse_stream_log_prob_weights, resolve_log_prob_weights


def _args(weight, sde_types=None, loss_type="policy_loss"):
    return Namespace(
        diffusion_log_prob_weight=None if weight is None else parse_stream_log_prob_weights(weight),
        diffusion_sde_type=sde_types or {"visual": "cps", "audio": "cps"},
        loss_type=loss_type,
    )


def test_unset_resolves_to_none():
    assert resolve_log_prob_weights(_args(None)) is None


@pytest.mark.parametrize(
    "weight, expected",
    [
        ("0.5", {"visual": 0.5, "audio": 0.5}),
        ("visual=0.7,audio=0.3", {"visual": 0.7, "audio": 0.3}),
        ("audio=0.25,visual=0.75", {"visual": 0.75, "audio": 0.25}),
        ("visual=1,audio=2", {"visual": 1.0, "audio": 2.0}),
    ],
)
def test_resolves_a_weight_per_scored_stream(weight, expected):
    assert resolve_log_prob_weights(_args(weight)) == expected


def test_weights_name_the_scored_streams_alone():
    sde_types = {"visual": "cps", "audio": "cps", "action": "ode"}

    assert resolve_log_prob_weights(_args("visual=0.4,audio=0.6", sde_types)) == {"visual": 0.4, "audio": 0.6}
    with pytest.raises(ValueError, match="give one value, or one for each of"):
        resolve_log_prob_weights(_args("visual=0.4,audio=0.3,action=0.3", sde_types))


@pytest.mark.parametrize(
    "weight, sde_types, loss_type, match",
    [
        pytest.param(
            "visual=1", None, "policy_loss", "give one value, or one for each of", id="a scored stream left out"
        ),
        pytest.param("0.5", None, "nft", "--loss-type nft has no Flow-GRPO ratio", id="the NFT loss"),
    ],
)
def test_rejects_weights_the_ratio_cannot_use(weight, sde_types, loss_type, match):
    with pytest.raises(ValueError, match=match):
        resolve_log_prob_weights(_args(weight, sde_types, loss_type))
