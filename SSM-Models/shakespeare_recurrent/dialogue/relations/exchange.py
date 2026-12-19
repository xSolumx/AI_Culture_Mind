"""Predict a speaker by following content-weighted transitions between previous speakers."""

import torch
from torch import nn

from .speech import NEW, WINDOW


def third_parties(seen, hits):
    # Rows are exchanges. Candidates must have spoken before this exchange.
    other = hits[:, :-1] * (seen[:, :-1].cumsum(1) > 0)
    other = other * (1 - seen[:, :-1]) * (1 - seen[:, 1:])
    return other / other.sum(-1, keepdim=True).clamp_min(1)


class Exchange(nn.Module):
    def __init__(
        self, vocab, hops, lexical=True, names=False, reroute=False, anchored=False
    ):
        super().__init__()
        self.hops = hops
        self.lexical = lexical
        width = 16
        self.names = names
        self.reroute = reroute
        self.anchored = anchored
        self.words = (
            nn.Embedding(vocab, width, padding_idx=0) if lexical or not names else None
        )
        self.local = nn.Sequential(
            nn.Linear(2 * WINDOW + 2 * width + 5, 48),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 1),
        )
        if hops:
            self.query = nn.Linear(width + 4, width)
            self.edge = nn.Sequential(
                nn.Linear(2 * (width + 4) + 2, 48),
                nn.SiLU(),
                nn.Linear(48, 2 * width + 1),
            )
            self.update = nn.GRUCell(width, width)
            self.adjust = nn.Sequential(
                nn.Linear(width + 2, 24), nn.SiLU(), nn.Linear(24, 1)
            )
            if reroute:
                self.gate = nn.Linear(width, 1)

    def forward(self, speakers, words, prosody, hits, intervention="", trace=False):
        # No absolute identity or position embedding for candidates.
        slots = torch.arange(NEW + 1, device=speakers.device)
        seen = (speakers[..., None] == slots).float()
        count = seen.sum(1)
        valid = (count > 0) | (slots == NEW)
        if self.lexical:
            emb = (
                self.words(words).sum(2)
                / (words != 0).sum(2, keepdim=True).clamp_min(1).sqrt()
            )
        else:
            emb = hits.new_zeros((*words.shape[:2], 16))
        if not (self.names or self.lexical) or intervention == "erase_names":
            hits = torch.zeros_like(hits)
        if intervention == "rotate":
            emb, hits = (
                torch.cat([x[:, :-1].roll(1, 1), x[:, -1:]], 1) for x in (emb, hits)
            )
        utter = torch.cat([emb, prosody], 2)
        last = utter[:, -1]
        history = seen.transpose(1, 2)
        own = (history @ emb) / count.clamp_min(1).unsqueeze(-1)
        features = torch.cat(
            [
                history,
                hits.transpose(1, 2),
                own,
                last[:, None].expand(-1, NEW + 1, -1),
                (slots == NEW).to(own).expand(len(last), -1).unsqueeze(-1),
            ],
            2,
        )
        scores = self.local(features).squeeze(-1).masked_fill(~valid, -torch.inf)
        if not self.hops:
            return scores

        # The directed event log is available before the next speaker is revealed.
        src, dst = seen[:, :-1], seen[:, 1:]
        recency = torch.linspace(0, 1, WINDOW - 1, device=words.device)[:, None].expand(
            len(last), -1, 1
        )
        addressed = (hits[:, :-1] * dst).sum(-1, keepdim=True)
        prior = utter[:, :-1]
        following = utter[:, 1:]
        if intervention == "rotate_edges":
            # Preserve all local features and graph endpoints. Reassign edge language.
            prior, following = (
                torch.cat([x[:, :, :-4].roll(1, 1), x[:, :, -4:]], 2)
                for x in (prior, following)
            )
            addressed = addressed.roll(1, 1)
        keys, values, bias = self.edge(
            torch.cat([prior, following, addressed, recency], 2)
        ).split([16, 16, 1], 2)
        if self.reroute and intervention != "no_route":
            other = third_parties(seen, hits)
            mix = self.gate(values).sigmoid() * other.sum(-1, keepdim=True)
            dst = (1 - mix) * dst + mix * other
        initial = torch.tanh(self.query(last))
        query = initial
        frontier = seen[:, -1]
        routes = []
        for _ in range(self.hops):
            if self.anchored or intervention in ("reset", "reset_person"):
                frontier = seen[:, -1]
            if intervention in ("reset", "reset_content"):
                query = initial
            strength = (keys * query[:, None]).sum(-1) / 4 + bias.squeeze(-1)
            # Allow weak retrieval from other people, including at a first appearance.
            match = (src * frontier[:, None]).sum(-1)
            weight = (strength + (match + 0.01).log()).softmax(-1)
            frontier = (weight[:, None] @ dst).squeeze(1)
            query = self.update((weight[:, None] @ values).squeeze(1), query)
            routes.append(frontier)
        direct = routes[0] if self.hops > 1 else frontier
        delta = self.adjust(
            torch.cat(
                [direct[..., None], frontier[..., None], query[:, None].expand_as(own)],
                2,
            )
        ).squeeze(-1)
        logits = scores + delta
        if trace:
            return logits, torch.stack(routes, 1)
        return logits
