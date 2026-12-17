# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired retrieval test. Only the pre-switch digits differ."""

from client_online import api, cut, node
from tokenizers import Tokenizer

CODES = ("417905", "725813", "226393", "268524", "352786", "394917", "437048", "563441")


def decoder():
    return Tokenizer.from_file(
        str((node / "cache").read_text().strip()) + "/tokenizer.json"
    )


async def assemble(session, port, *, at_cut=False):
    tok = decoder()
    system = (
        "Find the six digits in the Blue Heron memo. Ignore the unrelated "
        "event list. Return only the six digits without spaces, punctuation, "
        "or commentary."
    )
    events = [
        f"Line {i}: {v} at the {u}. The meeting took place on a weekday.\n"
        for i in range(2090)
        for v, u in [
            (
                ("Review", "Workshop", "Practice")[i % 3],
                ("museum", "school", "library", "office")[i % 4],
            )
        ]
    ]
    rows = []
    for code in CODES:
        memo = (
            f"\nBLUE HERON MEMO. The six-digit record number is {code}. "
            f"Copy {code} exactly when asked for the Blue Heron number.\n"
        )
        text = (
            "".join(events)
            if at_cut
            else "".join(events[:300]) + memo + "".join(events[300:])
        )
        text += "\nWhat is the six-digit record number for Blue Heron?"
        reply = await api(
            session,
            port,
            "tokenize",
            dict(
                model="glm-flash",
                messages=[
                    dict(role="system", content=system),
                    dict(role="user", content=text),
                ],
            ),
        )
        ids = reply["tokens"] + tok.encode("</think>\n\n", add_special_tokens=False).ids
        if at_cut:
            pos = cut - 96
            ids[pos:pos] = tok.encode(memo, add_special_tokens=False).ids
            assert code in tok.decode(ids[cut - 128 : cut])
        assert len(ids) > cut + 512
        assert code in tok.decode(ids[:cut]) and code not in tok.decode(ids[cut:])
        rows.append(ids)
    assert all(row[cut:] == rows[0][cut:] for row in rows)
    if at_cut:
        assert all(row[: cut - 128] == rows[0][: cut - 128] for row in rows)
    assert len({tuple(row[:cut]) for row in rows}) == len(rows)
    return rows


def verify(rows):
    tok = decoder()
    answers = [tok.decode(r["tokens"]).strip() for r in rows]
    print("retrieval", answers, flush=True)
    return dict(
        answers=answers,
        expected=CODES,
        correct=[a.startswith(n) for a, n in zip(answers, CODES, strict=True)],
    )
