from __future__ import annotations

import json
from pathlib import Path

import pytest

from ampform_dpd.io.serialization import load_workspace, validate_checksums

FIXTURE = Path(__file__).with_name("compass_phase_space.json")
"""COMPASS model with masses in the phase-space domain and four-momentum points.

Source:
https://github.com/RUB-EP1/amplitude-serialization/blob/2d75724dde80ae94c97d2ce0ab2673a8da489d9b/models/x2pipipi-compass-1391643.json
"""


@pytest.fixture
def definition() -> dict:
    return json.loads(FIXTURE.read_text())


def describe_phase_space_domain():
    def it_takes_masses_from_the_domain(definition: dict):
        domain = definition["domains"][0]
        domain["final_state"].reverse()
        domain["final_state"][0]["mass"] = 0.5  # index 3 after reversal
        workspace = load_workspace(definition)
        decay = next(iter(workspace.decays.values()))
        assert decay.initial_state.mass == 1.55
        assert decay.final_state[3].mass == 0.5
        assert decay.final_state[1].mass == 0.13956755

    def it_rejects_multiple_phase_space_domains(definition: dict):
        second = {**definition["domains"][0], "name": "second"}
        definition["domains"].append(second)
        with pytest.raises(ValueError, match="multiple phase-space domains"):
            load_workspace(definition)


def describe_validate_checksums():
    @pytest.mark.parametrize("backend", ["numpy", "jax"])
    def it_reproduces_checksums_on_four_momenta(definition: dict, backend: str):
        for point in definition["parameter_points"]:
            point["final_state"].reverse()
        workspace = load_workspace(definition)
        results = validate_checksums(workspace, backend=backend, rtol=1e-10)
        assert len(results) == 16
        assert all(result.passed for result in results)
        assert set(results[0].point) == {"sigma1", "sigma2", "sigma3"}

    def it_diagnoses_missing_final_state_indices(definition: dict):
        point = definition["parameter_points"][0]
        point["final_state"] = point["final_state"][:2]
        checksums = definition["misc"]["amplitude_model_checksums"]
        checksums[:] = [c for c in checksums if c["point"] == point["name"]][:1]
        (result,) = validate_checksums(load_workspace(definition), backend="numpy")
        assert not result.passed
        assert result.diagnostic is not None
        assert "final-state indices" in result.diagnostic

    def it_warns_about_off_shell_momenta(definition: dict):
        point = definition["parameter_points"][0]
        point["final_state"][0]["p"]["E"] += 0.1
        checksums = definition["misc"]["amplitude_model_checksums"]
        checksums[:] = [c for c in checksums if c["point"] == point["name"]][:1]
        with pytest.warns(UserWarning, match="off shell"):
            validate_checksums(load_workspace(definition), backend="numpy")
