<p align="center">
  <img src="assets/banner.svg" alt="stromdesk" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Deutsch</b>
</p>

**stromdesk** ist eine offene Umgebung für Reinforcement Learning, ein Benchmark und ein kleines trainiertes Modell für eine Aufgabe: die Kundinnen und Kunden eines fiktiven deutschen Stromanbieters per Chat oder Telefon zu betreuen, auf Deutsch oder Englisch, und dabei die Regeln einzuhalten, an die sich ein echter Anbieter halten muss.

> [!NOTE]
> **Öffentlich entwickelt.** Das Projekt beginnt in der Entwurfsphase. Noch steht hier kein Ergebnis: Jede Zahl wird erst eingetragen, wenn sie gemessen ist, mit Code-Version, Modell-Revision, Hardware und Seed. Fortschritt steht im [Build-Log](docs/BUILD_LOG.md), jede Entscheidung in einem [ADR](docs/adr/README.md). Die technische Dokumentation ist auf Englisch.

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

## Recht und Daten

Alle Kunden, Verträge, Zähler und Bankdaten sind synthetisch; IBANs sind absichtlich ungültig. Der Anbieter ist fiktiv. Die Regelklauseln sind für den Benchmark vereinfacht aus StromGVV, EnWG und der KI-Verordnung abgeleitet und **keine Rechtsberatung**.

## Lizenz

Code: [Apache-2.0](LICENSE). Daten und Aufgaben: CC-BY-4.0 ab ihrer ersten Veröffentlichung.
