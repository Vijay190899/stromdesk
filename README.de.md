<p align="center">
  <img src="assets/banner.svg" alt="stromdesk" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Deutsch</b>
</p>

**stromdesk** ist eine offene Umgebung für Reinforcement Learning, ein Benchmark und ein kleines trainiertes Modell für eine Aufgabe: die Kundinnen und Kunden eines fiktiven deutschen Stromanbieters per Chat oder Telefon zu betreuen, auf Deutsch oder Englisch, und dabei die Regeln einzuhalten, an die sich ein echter Anbieter halten muss.

> [!NOTE]
> **Öffentlich entwickelt.** Die Umgebung (Stufe 1), Benchmark [v0.1](https://github.com/Vijay190899/stromdesk/releases/tag/v0.1) mit den ersten Vergleichsmodellen (Stufe 2) und die Sprachspur mit ihren Vergleichsmessungen (Stufe 3) stehen. Das überwachte Feintuning (Stufe 4) hat sein Ziel erreicht; als Nächstes spielt ein größeres Modell den Kunden (v0.2), danach folgt Multi-Turn-RL (Stufe 5). Jede Zahl stammt aus einer eingecheckten Ergebnisdatei mit Code-Version, Modell-Revision, Hardware und Seed. Fortschritt steht im [Build-Log](docs/BUILD_LOG.md), jede Entscheidung in einem [ADR](docs/adr/README.md). Die technische Dokumentation ist auf Englisch.

## Worum es geht

- **Kleine Modelle, echte Regeln.** Ein Kundenservice-Agent muss die Identität prüfen, bevor er Daten anfasst, Kündigungsfristen beachten, offenlegen, dass er eine KI ist, und an einen Menschen übergeben, wenn es nötig ist. Kleine offene Modelle, die ein Versorger auf eigener Hardware betreiben könnte, schaffen das bisher selten. stromdesk misst, wie viel Nachtraining daran ändert.
- **Es gibt keinen Agenten-Benchmark für die deutsche Energiewirtschaft.** Bestehende Benchmarks decken Handel, Flugreisen, Telekommunikation und Ticketkauf ab, aber keinen Stromanbieter, keine Regeln aus dem deutschen Energierecht und keine Telefonate.
- **Belohnung, die ein Programm prüft.** Jede Episode wird per Code bewertet: am Endzustand der Datenbank und an nummerierten Regelklauseln. Kein Sprachmodell als Richter.

## Bestandteile

| Teil | Name | Inhalt |
|---|---|---|
| Umgebung | `stromdesk-gym` | Simuliertes Backoffice: Kunden, Verträge, Zähler, Zählerstände, Abschläge; Werkzeuge; Regelklauseln; Aufgabengenerator; Orakel; Bewertung |
| Benchmark | `stromdesk-bench` | Versionierte Aufgabensätze, Untergrenzen, Rangliste offener Modelle, Text- und Sprachspur |
| Sprachspur | — | Kundenäußerungen per TTS mit lizenzsauberen Stimmen, simulierte Telefonleitung, Spracherkennung |
| Modell | `stromdesk-agent` | Kleines offenes Modell, nachtrainiert mit SFT und anschließend Multi-Turn-GRPO |

## Stand

| Stufe | Ziel | Stand |
|---|---|---|
| 0 · Grundlagen | Repository, Dokumentation, Hardware- und Bibliothekstests | ✅ fertig |
| 1 · Umgebung | Datenbank, Werkzeuge, Regeln, Aufgabengenerator, Orakel, Bewertung | ✅ fertig |
| 2 · Benchmark v0.1 | Feste Aufgabensätze, Auswertung, Rangliste offener Modelle (Text) | ✅ fertig |
| 3 · Sprache | TTS → Telefonleitung → Spracherkennung, Sprachspur | ✅ fertig |
| 4 · SFT | Überwachtes Feintuning | 🔄 Ziel erreicht (99,7 % gegenüber 16,6 %); als Nächstes spielt ein größeres Modell den Kunden |
| 5 · GRPO | Multi-Turn-RL mit per Code geprüfter Belohnung | ⚪ |
| 6 · Veröffentlichung | Analyse, Modell- und Datensatzkarten | ⚪ |

Nach dem Feintuning (LoRA, 3.000 Gespräche, 3,6 Stunden auf der RTX 2070) löst Qwen3.5-2B im Mittel zweier Trainingsläufe 97 % der Dev-Aufgaben im Text (98,2 % und 96,1 %), untrainiert 16,6 %; über die Telefonleitung 72 %, weil das Modell falsch Verstandenes übernimmt und nicht nachfragt ([EXP-014](docs/experiments/EXP-014-sft-demonstrator.md)). Ein zweites Modell, zu zwei Dritteln mit Telefongesprächen trainiert, fragt nach und löst am Telefon 83 %, ohne messbaren Verlust im Text ([EXP-016](docs/experiments/EXP-016-sft-voice-data.md), [EXP-017](docs/experiments/EXP-017-sft-training-variance.md)). Alle verbliebenen Fehler im Text waren Rechenfehler. Das dritte Modell schreibt deshalb seine Rechnung auf, bevor es entscheidet, ohne dass der Kunde sie hört: **99,7 % im Text und 87,0 % am Telefon** im Mittel dreier Läufe; am Telefon wären rund 90 % erreichbar ([EXP-019](docs/experiments/EXP-019-calculate-before-deciding.md)). Training und Test nutzen denselben Kunden mit festen Formulierungen. Mit einem Kunden, den ein größeres Modell spielt, sind es 96,8 % ([EXP-018](docs/experiments/EXP-018-model-customer.md)). Auf dem nie benutzten Test-Split erreicht das Modell 99,8 %, genau wie auf Dev. Unbekannte Namen und Preise kosten nichts, neue Formulierungen des Anrufers 3,9 Punkte und längere Kündigungsfristen als im Training 6,5 Punkte ([EXP-020](docs/experiments/EXP-020-memorisation-audit.md)). Der Vergleichswert von 16,6 % ist fair: Darf der Anrufer auf Rückfragen antworten, schneidet kein untrainiertes Modell besser ab ([EXP-022](docs/experiments/EXP-022-plain-answers.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/sft-v01-de-dark.svg">
  <img src="assets/charts/sft-v01-de-light.svg" width="100%" alt="Balkendiagramm des Anteils gelöster Kontakte in Benchmark v0.1. Untrainiertes Qwen3.5-2B: 16,6 % im Text, 16,0 % am Telefon, unter „nichts tun“ (18 %). Feinabgestimmt demo-v1: 97,2 % und 72,0 %. Mit Telefongesprächen, demo-v2: 96,7 % und 83,3 %. Mit Rechennotizen, demo-v3: 99,7 % und 87,0 %.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/learned-v01-de-dark.svg">
  <img src="assets/charts/learned-v01-de-light.svg" width="100%" alt="Diagramm der Änderung gelöster Kontakte von demo-v3, wenn eine Sache neu ist, mit 95-%-Intervallen. Unbekannte Namen −0,2 Punkte, unbekannte Preise −0,3 und −0,1, andere Abschlagsgrenzen −1,8: keine jenseits der vorab festgelegten Grenze von −2. Neu formulierte Sätze des Anrufers −3,9, längere Kündigungsfristen −6,5, alles zusammen −5,5: davon hängt das Ergebnis ab.">
</picture>

Vor dem Training schlug kein untrainiertes offenes Modell die Strategie „nichts tun“ (18,4 % auf den ersten 500 Dev-Aufgaben; Qwen3.5-2B: 15,8 %). Über die Telefonleitung ändert sich daran nichts Messbares (Qwen3.5-2B: 16,0 %); Werte wie Kundennummern werden auf Deutsch zu 95 %, auf Englisch zu 87 % richtig verstanden. Zahlen: [Ergebnisse](docs/results/README.md).

## Recht und Daten

Alle Kunden, Verträge, Zähler und Bankdaten sind synthetisch; IBANs sind absichtlich ungültig. Der Anbieter ist fiktiv. Die Regelklauseln sind für den Benchmark vereinfacht aus StromGVV, EnWG und der KI-Verordnung abgeleitet und **keine Rechtsberatung**.

## Lizenz

Code: [Apache-2.0](LICENSE). Daten und Aufgaben: CC-BY-4.0 ab ihrer ersten Veröffentlichung.
