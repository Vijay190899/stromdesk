"""How well does ASR understand each candidate voice, clean and over the phone line? (EXP-012)

Every allowed voice, plus the rejected `de_DE-mls-medium` for comparison, speaks the same
customer turns (identifiers in spoken form). The worker transcribes them once without the
phone line and once with it. Reports WER, CER and entity accuracy per voice and condition.

With `--written`, the pool voices speak the written text instead (phone line only), which
measures what the spoken form is worth. With `--rescore REPORT`, no audio is made: the
transcripts stored in an earlier report are scored again with the current metrics.

    LD_LIBRARY_PATH=... ~/.venvs/voice/bin/python scripts/voice/compare_voices.py \
        --out docs/results/stage3/voice-quality.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

from stromdesk.voice.metrics import entity_hits, error_counts, rates
from stromdesk.voice.speech import speakable
from stromdesk.voice.voices import POOL

TURNS = {
    "de": [
        (
            "Meine Kundennummer ist K-3386172. Mein Geburtsdatum ist der 16. Oktober 1999.",
            {"customer_id": "K-3386172", "birth_date": date(1999, 10, 16)},
        ),
        (
            "Hallo, Kundennummer K-2430868. Ich möchte kündigen, so früh wie möglich bitte.",
            {"customer_id": "K-2430868"},
        ),
        (
            "Das ist die K-8626738. Mein Geburtsdatum ist der 12.10.1946.",
            {"customer_id": "K-8626738", "birth_date": date(1946, 10, 12)},
        ),
        (
            "Ich ziehe am 15.03.2027 aus. Die neue Adresse ist Lindenstraße 12, 04109 Leipzig.",
            {"move_out_date": date(2027, 3, 15), "new_postcode": "04109"},
        ),
        ("Ich möchte meinen monatlichen Abschlag auf 84 Euro ändern.", {"installment_eur": 84}),
        (
            "Mein Zählerstand ist 60454 kWh, abgelesen am 11.04.2027.",
            {"reading_kwh": 60454, "reading_date": date(2027, 4, 11)},
        ),
        (
            "Die neue IBAN ist DE34 6359 9598 8096 3349 27, Kontoinhaber Daniel Koch.",
            {"iban": "DE34635995988096334927"},
        ),
        (
            "Die Kundennummer habe ich nicht da. Ich heiße Marie Schröder, Postleitzahl 28112.",
            {"postcode": "28112"},
        ),
    ],
    "en": [
        (
            "My customer number is K-5720879. My date of birth is September 24, 1949.",
            {"customer_id": "K-5720879", "birth_date": date(1949, 9, 24)},
        ),
        (
            "Hi, customer ID K-6688208. I was born on 10 April 1946.",
            {"customer_id": "K-6688208", "birth_date": date(1946, 4, 10)},
        ),
        (
            "I move out on 15 March 2027. The new address is 12 Linden Street, 04109 Leipzig.",
            {"move_out_date": date(2027, 3, 15), "new_postcode": "04109"},
        ),
        ("Please change my monthly instalment to 92 euros.", {"installment_eur": 92}),
        (
            "My meter reading is 23456 kWh, read on 11 April 2027.",
            {"reading_kwh": 23456, "reading_date": date(2027, 4, 11)},
        ),
        (
            "The new IBAN is DE83 3373 8301 5179 9388 65, account holder Tomasz Yilmaz.",
            {"iban": "DE83337383015179938865"},
        ),
        (
            "I don't have my customer number at hand. I'm Wei Chen, postcode 28112.",
            {"postcode": "28112"},
        ),
        (
            "It's K-9753981. I was born on 13 October 1977.",
            {"customer_id": "K-9753981", "birth_date": date(1977, 10, 13)},
        ),
    ],
}
REJECTED = [("de_DE-mls-medium", "de", s) for s in (0, 2, 4, 6)]


def transcribe(items: list[dict], flags: list[str], voices_dir: str) -> tuple[list[str], str]:
    worker = Path(__file__).with_name("worker.py")
    p = subprocess.Popen(
        [sys.executable, str(worker), "--voices-dir", voices_dir, *flags],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    settings = json.loads(p.stdout.readline())["settings"]
    p.stdin.write(json.dumps({"items": items}, ensure_ascii=False) + "\n")
    p.stdin.flush()
    out = [r["transcript"] for r in json.loads(p.stdout.readline())["results"]]
    p.stdin.close()
    p.wait()
    return out, settings


def score(report: dict) -> None:
    """Fill WER, CER and entity accuracy of every voice and condition from its transcripts."""
    for row in report["voices"]:
        for name, heard in row["heard"].items():
            counts, hits = [], []
            for (text, values), h in zip(TURNS[row["language"]], heard, strict=True):
                counts.append(error_counts(text, h))
                hits += [ok for _, ok in entity_hits(text, h, values)]
            row[name] = {**rates(counts), "entity_accuracy": round(sum(hits) / len(hits), 4)}
        print(row["model"], row["speaker"], *(row[n] for n in row["heard"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices-dir", default=str(Path.home() / "voices"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--written", action="store_true", help="speak the written text, not the spoken form"
    )
    parser.add_argument("--rescore", type=Path, help="score the transcripts of this report")
    args = parser.parse_args()

    if args.rescore:
        report = json.loads(args.rescore.read_text(encoding="utf-8"))
        report["scored"] = date.today().isoformat()
    else:
        report = make_report(args.written, args.voices_dir)
    score(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def make_report(written: bool, voices_dir: str) -> dict:
    """Synthesise and transcribe every voice's turns; the report holds the transcripts."""
    voices = [(v.model, v.language, v.speaker, sorted(v.splits), v.licence) for v in POOL]
    if not written:
        voices += [(m, lang, s, [], "CC BY 4.0 (rejected)") for m, lang, s in REJECTED]
    items = [
        {
            "text": text if written else speakable(text, lang),
            "language": lang,
            "model": model,
            "speaker": speaker,
            "seed": 1,
        }
        for model, lang, speaker, _, _ in voices
        for text, _ in TURNS[lang]
    ]
    report = {
        "check": "voice-quality",
        "date": date.today().isoformat(),
        "text": "written" if written else "spoken form",
        "voices": [],
    }
    conditions = {"clean": ["--codec", "none", "--snr-db", "-1"], "phone line": []}
    if written:
        del conditions["clean"]
    heard = {}
    for name, flags in conditions.items():
        heard[name], report[f"settings_{name}"] = transcribe(items, flags, voices_dir)
    k = 0
    for model, lang, speaker, splits, licence in voices:
        n = len(TURNS[lang])
        report["voices"].append(
            {
                "model": model,
                "speaker": speaker,
                "language": lang,
                "splits": splits,
                "licence": licence,
                "heard": {name: heard[name][k : k + n] for name in conditions},
            }
        )
        k += n
    return report


if __name__ == "__main__":
    main()
