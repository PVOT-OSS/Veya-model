# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Query–passage pairs for search by meaning: the request encoder reads the query, the action encoder the item, and
their scores learn to rank items as the teacher does (`veya_model.search` measures it).

Nothing here is labelled or generated. Queries are WordNet lemmas of one to three common words ("italian food",
"dentist"); passages are the dialogue sets' user turns and WordNet's usage examples of four words or more ("i need a
table for two somewhere italian"). The teacher embeds queries as `query:` and passages as `passage:`, and each passage
keeps the queries it ranks highest among all of them. A training batch draws passages, one of each passage's queries,
and makes the student's query→passage and passage→query distributions follow the teacher's (`train.Settings.search_*`).
Sources and licences are `phrases.py`'s.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch

from veya_model import phrases

QUERY_WORDS = 3
PASSAGE_WORDS = 4
NEAREST = 4


@dataclass
class Pairs:
    queries: list[str]
    passages: list[str]
    Q: torch.Tensor  # the teacher's query embeddings, a row per query
    P: torch.Tensor  # ... and passage embeddings
    nearest: torch.Tensor  # [passages, NEAREST]: the queries the teacher ranks highest for each passage

    def draw(self, n: int, rng: random.Random) -> tuple[list[int], list[int]]:
        """[n] distinct passages and, for each, one of its nearest queries."""
        chosen = rng.sample(range(len(self.passages)), min(n, len(self.passages)))
        return [int(self.nearest[p, rng.randrange(self.nearest.shape[1])]) for p in chosen], chosen


def texts(exclude: set[str], teacher: str, cap: int, seed: int) -> tuple[list[str], list[str]]:
    """(queries, passages), cleaned like `phrases.build` and without [exclude]; at most [cap] passages (a seeded
    sample; 0: all)."""
    from veya_model.matcher import english
    from veya_model.teacher import words

    normalize = english().normalize
    common = set(words(teacher))
    lemmas = (t for t in phrases.wordnet(examples=False) if t.islower())
    queries = [q for q in phrases.clean(lemmas, normalize, exclude)
               if len(q.split()) <= QUERY_WORDS and all(w in common for w in q.split())]
    found = [*phrases.dialogue(), *phrases.wordnet(lemmas=False)]
    passages = [p for p in phrases.clean(found, normalize, exclude) if len(p.split()) >= PASSAGE_WORDS]
    if cap and len(passages) > cap:
        passages = sorted(random.Random(f"{seed}/passages").sample(passages, cap))
    return queries, passages


def mine(Q: torch.Tensor, P: torch.Tensor, k: int = NEAREST, chunk: int = 4096) -> torch.Tensor:
    """For each row of [P], the indices of the [k] rows of [Q] with the highest dot product."""
    return torch.cat([(P[i : i + chunk] @ Q.T).topk(k, dim=1).indices for i in range(0, len(P), chunk)])


def build(exclude: set[str], teacher: str, cap: int, seed: int,
          embed: Callable[[Sequence[str], str], torch.Tensor]) -> Pairs:
    """[embed](texts, kind) gives the teacher's embeddings (kind "request" for queries, "card" for passages)."""
    queries, passages = texts(exclude, teacher.split(",")[0], cap, seed)
    Q, P = embed(queries, "request"), embed(passages, "card")
    return Pairs(queries, passages, Q, P, mine(Q, P))


def loss(student_q: torch.Tensor, student_p: torch.Tensor, teacher_q: torch.Tensor, teacher_p: torch.Tensor,
         t_student: float, t_teacher: float) -> torch.Tensor:
    """KL from the teacher's to the student's distribution over the batch's passages for each query, and over its
    queries for each passage (unit rows; the student's are its semantic embeddings)."""
    import torch.nn.functional as F

    s = student_q @ student_p.T / t_student
    t = teacher_q @ teacher_p.T / t_teacher
    forward = F.kl_div(torch.log_softmax(s, 1), torch.softmax(t, 1), reduction="batchmean")
    backward = F.kl_div(torch.log_softmax(s.T, 1), torch.softmax(t.T, 1), reduction="batchmean")
    return 0.5 * (forward + backward)


def checked(texts_: Iterable[str]) -> set[str]:
    """Normalised texts to keep out of the pairs."""
    from veya_model.matcher import english

    normalize = english().normalize
    return {normalize(t) for t in texts_}
