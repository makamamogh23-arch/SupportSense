"""Rule-based escalation cues: a safety net under the learned escalation score.

Written from the label rules in data/gold/README.md, one pattern group per trigger, and
NOT tuned on the synthetic test tickets (they were only scored after the rules were
fixed). Models trained on Bitext miss most non-profane escalations on new products, so
any cue here sends the ticket to a person regardless of the model's score.

Deliberately excluded, as the label rules say: mild swearing alone ("damn", "bloody",
"hell"), a plain request to cancel or get a refund, and "I can't do X" on its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_F = re.IGNORECASE

CUES: dict[str, tuple[re.Pattern[str], ...]] = {
    "strong_profanity_or_insult": (
        re.compile(r"\bf+u+c+k+\w*|\bf\*+k\w*|\bwtf\b|\bshit\w*|\bbullshit\b", _F),
        re.compile(r"\b(idiots?|morons?|incompetent|useless (company|people|support|service)|"
                   r"scam(mers?)?|rip[- ]?off|thie(f|ves)|clowns)\b", _F),
    ),
    "explicit_anger": (
        re.compile(r"\b(furious|livid|outraged|enraged|infuriat\w*|so angry|really angry|extremely angry|"
                   r"absolutely angry|pissed( off)?)\b", _F),
        re.compile(r"\b(unacceptable|disgraceful|outrageous|appalling|pathetic)\b", _F),
        re.compile(r"\bworst (service|company|experience|support|app|product)\b", _F),
        re.compile(r"\b(fed up|sick (and tired )?of|had enough|last straw|done waiting|beyond frustrat\w*)\b", _F),
    ),
    "threat": (
        re.compile(r"\bor (else )?(i('ll| will| am going to| am gonna|'m going to|'m gonna)? )?"
                   r"(cancel|leave|switch|dispute|sue|report|close my account|take (my )?business)", _F),
        re.compile(r"\b(dispute|disputing|chargeback|charge[- ]back|reverse) (the |this |that )?"
                   r"(charge|payment|transaction)", _F),
        re.compile(r"\b(contact(ing)?|call(ing)?) my (bank|card (company|issuer)|credit card company)\b", _F),
        re.compile(r"\b(sue|suing|lawsuit|lawyer|attorney|legal action|small claims|consumer (court|forum))\b", _F),
        re.compile(r"\b(leave|leaving|post|posting|write|writing) (a |an )?(bad|negative|terrible|1[- ]star|one[- ]star|honest) review", _F),
        re.compile(r"\b(report(ing)?|complain(ing)?) (you |this )?to (the )?(bbb|better business bureau|regulator|ombudsman|"
                   r"consumer protection|authorities|rbi|cfpb|ftc)\b", _F),
        re.compile(r"\b(switch(ing)? to|moving to|going with) (a |your )?competitor", _F),
        re.compile(r"\bnever (use|using|buy|buying|recommend) (you|your|this)\w* .{0,30}again\b", _F),
    ),
    "manager_demand": (
        re.compile(r"\b(manager|supervisor|someone in charge|higher[- ]up|senior (staff|person|agent))\b", _F),
        re.compile(r"\bescalat(e|ed|es|ing|ion)\b", _F),
    ),
    "repeated_failure": (
        re.compile(r"\b(tried|attempted|contacted|called|emailed|written|wrote|messaged|asked|reported|requested)\b"
                   r".{0,60}\b(twice|three times|four times|five times|\d+ times|several times|multiple times|"
                   r"many times|again and again|over and over|countless times)\b", _F),
        re.compile(r"\b(keeps|kept|continues to|continue to) (fail|failing|happen|happening|crash|crashing|charg|"
                   r"declin|reject|error|break|breaking|going wrong)", _F),
        re.compile(r"\b(for|over) the (past|last) (\d+|few|several|two|three|four) (days|weeks|months)\b", _F),
        re.compile(r"\b(\d+(st|nd|rd|th)|second|third|fourth|fifth|another) time\b.{0,40}\b(i|this|it)\b", _F),
        re.compile(r"\b(already|still) (tried|contacted|called|emailed|reported|asked)\b.{0,60}\b"
                   r"(no (reply|response|help|luck|answer)|nothing|nobody|no one|still|didn'?t|did not|won'?t|doesn'?t|failed)", _F),
    ),
}


@dataclass(frozen=True)
class CueMatch:
    cue: str
    text: str


def escalation_cues(text: str) -> list[CueMatch]:
    """Every cue group that fires on the text, with the matched span."""
    found = []
    for cue, patterns in CUES.items():
        for pattern in patterns:
            m = pattern.search(text)
            if m:
                found.append(CueMatch(cue, m.group(0)))
                break
    return found
