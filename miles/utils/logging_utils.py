import json
import logging
from collections.abc import Mapping, Sequence

_LOGGER_CONFIGURED = False

REDACTED_ARG_KEYS = (
    "sglang_admin_api_key",
    "sglang_api_key",
    "admin_api_key",
    "api_key",
    "wandb_key",
)
REDACTED_ENV_KEYS = frozenset(
    {
        "ADMIN_API_KEY",
        "API_KEY",
        "GITHUB_TOKEN",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "SGLANG_ADMIN_API_KEY",
        "SGLANG_API_KEY",
        "WANDB_API_KEY",
        "WANDB_KEY",
    }
)
REDACTED_ENV_SUFFIXES = (
    "_ACCESS_KEY",
    "_ACCESS_TOKEN",
    "_API_KEY",
    "_AUTH_TOKEN",
    "_PASSWORD",
    "_SECRET",
    "_SECRET_KEY",
    "_TOKEN",
)
REDACTED_ENV_MAP_FIELDS = (
    "env_vars",
    "extra_env_vars",
    "rollout_env_vars",
    "runtime_env",
    "server_env",
    "sglang_env_vars",
    "sglang_server_env",
    "train_env_vars",
)


def _is_sensitive_key(key: str) -> bool:
    upper = key.upper()
    return upper in REDACTED_ENV_KEYS or upper.endswith(REDACTED_ENV_SUFFIXES) or key in REDACTED_ARG_KEYS


def _is_env_map_field(field: str) -> bool:
    return field in REDACTED_ENV_MAP_FIELDS or field.endswith(("_env_vars", "_runtime_env", "_server_env"))


def _redact_env_mapping(mapping: Mapping) -> dict:
    redacted = {}
    for key, val in mapping.items():
        if isinstance(val, Mapping):
            redacted[key] = _redact_env_mapping(val)
            continue
        if val and isinstance(key, str) and _is_sensitive_key(key):
            redacted[key] = "[REDACTED]"
            continue
        redacted[key] = val
    return redacted


def _redact_json_env_arg(value: str) -> str:
    try:
        parsed = json.loads(value)
    except ValueError:
        return value
    if isinstance(parsed, Mapping):
        return json.dumps(_redact_env_mapping(parsed))
    return value


def _resolve_argv_flag(flag: str, known_keys: Sequence[str]) -> str:
    norm_flag = flag.lstrip("-").replace("-", "_")
    if not norm_flag or not known_keys or not flag.startswith("--") or norm_flag in known_keys:
        return norm_flag
    matches = [key for key in known_keys if key.startswith(norm_flag)]
    return matches[0] if len(matches) == 1 else norm_flag


def redact_cli_argv(argv: Sequence[str], args: Mapping | object | None = None) -> list[str]:
    if not argv:
        return []
    args_map = args if isinstance(args, Mapping) else (vars(args) if args is not None else None)
    known_keys = tuple(k for k in args_map if isinstance(k, str)) if args_map else ()
    redacted = [argv[0]]
    index = 1
    while index < len(argv):
        token = argv[index]
        if token == "--":
            redacted.extend(argv[index:])
            break
        if token.startswith("-"):
            flag, sep, inline_value = token.partition("=")
            resolved = _resolve_argv_flag(flag, known_keys)
            if sep:
                if inline_value and _is_sensitive_key(resolved):
                    redacted.append(f"{flag}=[REDACTED]")
                elif inline_value and _is_env_map_field(resolved):
                    redacted.append(f"{flag}={_redact_json_env_arg(inline_value)}")
                else:
                    redacted.append(token)
                index += 1
                continue
            redacted.append(token)
            if index + 1 < len(argv):
                next_val = argv[index + 1]
                is_arg_val = not next_val.startswith("--") or (
                    args_map is not None and next_val == args_map.get(resolved)
                )
                if is_arg_val and next_val and _is_sensitive_key(resolved):
                    redacted.append("[REDACTED]")
                    index += 2
                    continue
                if is_arg_val and next_val and _is_env_map_field(resolved):
                    redacted.append(_redact_json_env_arg(next_val))
                    index += 2
                    continue
            index += 1
            continue
        redacted.append(token)
        index += 1
    return redacted


def redact_args_snapshot(args: Mapping | object) -> dict:
    raw = args if isinstance(args, Mapping) else vars(args)
    snapshot = dict(raw)
    for key in REDACTED_ARG_KEYS:
        if snapshot.get(key):
            snapshot[key] = "[REDACTED]"
    for field, env_map in snapshot.items():
        if isinstance(env_map, Mapping) and _is_env_map_field(field):
            snapshot[field] = _redact_env_mapping(env_map)
    return snapshot


# ref: SGLang
def configure_logger(prefix: str = ""):
    global _LOGGER_CONFIGURED
    if _LOGGER_CONFIGURED:
        return

    _LOGGER_CONFIGURED = True

    logging.basicConfig(
        level=logging.INFO,
        format=f"[%(asctime)s{prefix}] %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
