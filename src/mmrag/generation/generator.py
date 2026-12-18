"""Answer generation with the shared prompt, and citation parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from mmrag.common import config
from mmrag.generation.prompt import Context, render


@dataclass
class Generation:
    answer: str
    cited: list[str] = field(default_factory=list)  # context ids cited in the answer, in order
    abstained: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    prompt: str = ""


def parse_citations(answer: str, context_ids: list[str]) -> list[str]:
    """Context ids that occur in the answer, in order of first mention. Matching is on the
    exact id with boundaries, so a table id does not match inside one of its row ids."""
    found: list[tuple[int, str]] = []
    for cid in context_ids:
        m = re.search(rf"(?<![\w-]){re.escape(cid)}(?![\w-])", answer)
        if m:
            found.append((m.start(), cid))
    return [c for _, c in sorted(found)]


# A first sentence that says the excerpts lack the answer ("The provided excerpts do not
# contain information on ...") is a declined answer even without the token.
_DECLINE = re.compile(
    r"^\W*(?:the\s+)?(?:provided\s+|given\s+)?(?:manual\s+)?excerpts?\s+(?:do|does)\s+not\s+"
    r"(?:contain|include|provide|give|mention|cover|address|specify|state)\b"
    r"|^\W*(?:there\s+is\s+)?no\s+(?:information|data|details?)\s+(?:is\s+)?(?:given|provided|available|about|on|in)\b",
    re.I)


def is_abstention(answer: str, token: str) -> bool:
    a = answer.strip()
    if a.startswith(token) or (token in a and len(a) < len(token) + 80):
        return True
    first = re.split(r"(?<=[.!?])\s", a, maxsplit=1)[0]
    return bool(_DECLINE.search(first))


class Generator:
    def __init__(self, vlm: Any | None = None, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or config.load("pipeline")["generation"]
        self._vlm = vlm

    @property
    def vlm(self) -> Any:
        if self._vlm is None:
            from mmrag.common import models

            self._vlm = models.vlm()
        return self._vlm

    def generate(self, question: str, ctx: Context, repair: tuple[str, str] | None = None) -> Generation:
        """`repair`: (previous answer, verifier feedback) for one corrected attempt."""
        prompt = render(question, ctx)
        if repair is not None:
            from mmrag.common import config as _config

            prompt += _config.load("verify")["repair_prompt_suffix"].format(answer=repair[0], feedback=repair[1])
        images = []
        by_id = {i.id: i for i in ctx.items}
        for fid in ctx.images:
            with Image.open(by_id[fid].image_path) as im:
                im.load()
                images.append(im.convert("RGB"))
        r = self.vlm.generate(prompt, images=images or None, system=self.cfg["system"],
                              max_new_tokens=int(self.cfg["max_new_tokens"]))
        text = r.text.strip()
        return Generation(answer=text, cited=parse_citations(text, ctx.ids),
                          abstained=is_abstention(text, self.cfg["abstain_token"]),
                          prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                          latency_s=r.latency_s, prompt=prompt)
