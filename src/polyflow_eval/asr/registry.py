"""Facts about known ASR models that the benchmark table shows.

Each fact comes from the model's Hugging Face page, read on the date given.
``trained_on_cmu`` matters because the benchmark's test set comes from the CMU
Haitian Creole corpus: a model trained on that corpus may have heard the test
recordings, so its score is not comparable with the others.

- ``"yes"``: the model card names CMU data in training.
- ``"unknown"``: the training data is not public, or does not say.
Nothing is marked ``"no"``: no card here proves CMU was left out.
"""

from __future__ import annotations

from typing import Optional

CHECKED_ON = "2026-11-21"

MODELS: dict[str, dict] = {
    "openai/whisper-tiny": {"parameters": "38M", "license": "apache-2.0", "trained_on_cmu": "unknown",
                            "source": "training data not public"},
    "openai/whisper-small": {"parameters": "242M", "license": "apache-2.0", "trained_on_cmu": "unknown",
                             "source": "training data not public"},
    "openai/whisper-large-v3": {"parameters": "1.54B", "license": "apache-2.0", "trained_on_cmu": "unknown",
                                "source": "training data not public"},
    "openai/whisper-large-v3-turbo": {"parameters": "809M", "license": "mit", "trained_on_cmu": "unknown",
                                      "source": "training data not public"},
    "facebook/mms-1b-all": {"parameters": "965M", "license": "cc-by-nc-4.0 (non-commercial)",
                            "trained_on_cmu": "unknown", "source": "model card does not list CMU"},
    "phatjmo/whisper-medium-hat": {"parameters": "764M", "license": "apache-2.0", "trained_on_cmu": "yes",
                                   "source": "model card: fine-tuned on phatjmo/cmu_haitian"},
    "jsbeaudry/Oswald-ASR-0.6-V2": {"parameters": "0.6B (per name)", "license": "apache-2.0",
                                    "trained_on_cmu": "yes",
                                    "source": "model card: read_cmu, 12.1 h, 3,782 training clips"},
}


def model_facts(model_id: Optional[str]) -> dict:
    facts = MODELS.get(model_id or "")
    if facts is None:
        return {"parameters": None, "license": None, "trained_on_cmu": "unknown",
                "source": "not in polyflow_eval.asr.registry"}
    return {**facts, "checked_on": CHECKED_ON}
