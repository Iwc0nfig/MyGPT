import torch
from typing import Dict, Any


def unwrap(model):
    """Return the underlying nn.Module, unwrapping torch.compile and DDP wrappers.

    Handles:
    - torch.compile wrappers with attribute `_orig_mod`
    - DataParallel/DistributedDataParallel via `.module`
    """
    m = model
    # Unwrap repeatedly in case of nested wrappers
    while True:
        if hasattr(m, "_orig_mod"):
            m = getattr(m, "_orig_mod")
            continue
        if hasattr(m, "module"):
            m = getattr(m, "module")
            continue
        break
    return m


def _strip_prefix(sd: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    if not any(k.startswith(prefix) for k in sd.keys()):
        return sd
    return { (k[len(prefix):] if k.startswith(prefix) else k): v for k, v in sd.items() }


def clean_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a state_dict by removing wrapper prefixes like `_orig_mod.` and `module.`.

    Accepts either a raw state_dict or a checkpoint dict containing `state_dict`.
    """
    sd = state
    # Common pattern: checkpoint dict contains a nested 'state_dict'
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    # Remove known wrapper prefixes
    sd = _strip_prefix(sd, "_orig_mod.")
    sd = _strip_prefix(sd, "module.")
    return sd


def load_weights(model, path, *, device="cpu", strict: bool = True):
    """Load weights into `model` from `path`, unwrapping/cleaning prefixes as needed.

    - Loads checkpoint with safe map_location
    - Strips `_orig_mod.` and `module.` prefixes if present
    - Loads into the unwrapped target module
    Returns the result of `load_state_dict` (missing, unexpected) for inspection.
    """
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        # Older torch without weights_only flag
        state = torch.load(path, map_location=device)
    sd = clean_state_dict(state)
    target = unwrap(model)
    return target.load_state_dict(sd, strict=strict)


def safe_state_dict(model) -> Dict[str, Any]:
    """Get a clean state_dict from a (possibly wrapped/compiled) model for saving.

    Ensures the saved keys match the underlying module names without wrapper prefixes.
    """
    return unwrap(model).state_dict()

