"""Per-request Strata workload hints, with no paths or routing authority."""
from contextlib import contextmanager
from contextvars import ContextVar

_CURRENT = ContextVar("motoko_expert_workload_profile", default="default")


def active_profile(explicit=None):
    value = _CURRENT.get() if explicit is None else explicit
    if value not in ("default", "general-v1", "legacy"):
        raise ValueError("unsupported Motoko expert workload profile")
    return value


@contextmanager
def profile_scope(profile):
    token = _CURRENT.set(active_profile(profile))
    try:
        yield
    finally:
        _CURRENT.reset(token)


def attach(payload, route, profile, cancel_event=None):
    from .model_io import endpoint_is_unix, route_json_request
    policy = route.get("request_policy", {})
    capability = policy.get("expert_profiles") if isinstance(policy, dict) else None
    if capability is None:
        return
    if (not isinstance(capability, dict) or set(capability) != {"protocol_version"}
            or type(capability["protocol_version"]) is not int or capability["protocol_version"] != 1):
        raise ValueError("unsupported expert profile protocol")
    if not endpoint_is_unix(str(route.get("endpoint", ""))):
        raise ValueError("expert profiles require the declared private Unix model route")
    profile = active_profile(profile)
    props = route_json_request(route, "/props", method="GET", timeout=4500,
        socket_activation_min_timeout=4500, cancel_event=cancel_event)
    live = props.get("strata_expert_profiles")
    if live == {"protocol_version": 1} and type(live.get("protocol_version")) is int:
        payload["expert_workload"] = {"app": "motoko", "profile": profile}
