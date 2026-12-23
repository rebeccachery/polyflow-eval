"""Facts about known ASR models that the benchmark table shows.

Each fact comes from the model's Hugging Face page, read on
``CHECKED_ON`` unless the entry has its own ``checked_on``.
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
    # Omnilingual ASR: the paper (arXiv 2511.09690) does not name CMU, but part of its training data is an
    # unnamed internal dataset, so CMU cannot be ruled out.
    **{f"hf-audio/omniasr-{name}-v2": {"parameters": size, "license": "apache-2.0", "trained_on_cmu": "unknown",
                                       "source": "paper does not list CMU; some training data is not named",
                                       "checked_on": "2026-12-22"}
       for name, size in (("ctc-1b", "975M"), ("llm-1b", "2.28B"), ("llm-3b", "4.38B"), ("llm-7b", "7.80B"))},
    "techniquea2z/omniasr-ctc-1b-v2-kreyol": {"parameters": "975M + adapter", "license": "other (see model card)",
                                              "trained_on_cmu": "yes",
                                              "source": "model card: 8.9 h of CMU; its test split may differ from ours",
                                              "checked_on": "2026-12-22"},
}


def model_facts(model_id: Optional[str]) -> dict:
    facts = MODELS.get(model_id or "")
    if facts is None:
        return {"parameters": None, "license": None, "trained_on_cmu": "unknown",
                "source": "not in polyflow_eval.asr.registry"}
    return {**facts, "checked_on": facts.get("checked_on", CHECKED_ON)}
