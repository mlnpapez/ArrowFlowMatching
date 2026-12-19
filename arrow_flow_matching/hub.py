"""Loading a released checkpoint, whichever architecture version it belongs to."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from arrow_flow_matching.v1 import ArrowFlowMatchingNet

#: The class of each architecture version, keyed by the ``arch_version`` its
#: ``config.json`` carries.  A new version adds its entry and changes nothing else,
#: so a model released years apart from another still loads through one call.
VERSIONS = {"v1": ArrowFlowMatchingNet}


def _config(repo_id: str, **kwargs) -> dict:
    """The configuration of a released model, from a local directory or the Hub."""
    local = Path(repo_id, "config.json")
    path = local if local.exists() else Path(hf_hub_download(repo_id, "config.json", **kwargs))
    return json.loads(path.read_text())


def load_afm(repo_id: str, **kwargs):
    """Load a released model by its version, in evaluation mode.

    Parameters
    ----------
    repo_id : str
        A Hub repository such as ``"mlnpapez/afm-v1-base"``, or a path to a
        directory holding ``config.json`` and ``model.safetensors``.
    **kwargs
        Passed on to ``from_pretrained``, such as ``revision`` or ``cache_dir``.

    Returns
    -------
    ArrowFlowMatchingNet
        The model the configuration's ``arch_version`` names.

    Examples
    --------
    >>> model = load_afm("mlnpapez/afm-v1-nano")
    >>> model.predict_smiles(["[CH3:1][Br:2].[OH-:3]"])
    """
    return VERSIONS[_config(repo_id, **kwargs)["arch_version"]].from_pretrained(repo_id, **kwargs).eval()
