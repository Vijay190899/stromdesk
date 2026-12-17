"""Controlled changes to the tasks, to tell what a model has learned from what it remembers.

In benchmark v0.1 the tariffs, the limits in the policy, the names and the sentences are the same
in training and in the test. A model can then pass by recalling them. A shift changes exactly one
of them and leaves the rest of the task as it was: the same seed gives the same customer, request
and complications, so results with and without a shift are compared task by task (EXP-020).

    names     first and last names, streets and cities that occur in no v0.1 task
    wording   new sentences for everything the caller says
    prices    "round": unseen prices in whole cents and euros
              "cents": unseen prices with two decimals, as on real contracts
    notice    special contracts with other notice periods than 30 days
    band      other limits for instalments in the policy text (and in the checks)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, fields
from typing import Literal

from stromdesk.domain import Contract, Language, Terms

NOTICE_DAYS = (21, 28, 42, 45, 60, 90)
BANDS = ((70, 130), (75, 140), (85, 160), (90, 125), (65, 180))


@dataclass(frozen=True)
class Shift:
    names: bool = False
    wording: bool = False
    prices: Literal["", "round", "cents"] = ""
    notice: bool = False
    band: bool = False

    @classmethod
    def parse(cls, text: str) -> Shift | None:
        """ "names,prices=cents" -> Shift(names=True, prices="cents"); "" -> None."""
        values: dict[str, bool | str] = {}
        for part in filter(None, text.split(",")):
            key, _, value = part.partition("=")
            if key not in {f.name for f in fields(cls)} or (key == "prices") != bool(value):
                raise ValueError(f"unknown shift {part!r}")
            if key == "prices" and value not in ("round", "cents"):
                raise ValueError(f"unknown prices {value!r}")
            values[key] = value or True
        return cls(**values) if values else None  # type: ignore[arg-type]

    def apply_terms(self, contract: Contract, rng: random.Random) -> None:
        """New prices and notice period for one contract. The instalment is set by the caller."""
        basic = contract.tariff == "basic_supply"
        if self.prices == "round":
            known = {(40, 14), (32, 12)}
            pair = (32, 12)
            while pair in known:
                pair = (rng.randint(24, 49), rng.randint(8, 22))
            contract.energy_price_ct, contract.base_price_eur = float(pair[0]), float(pair[1])
        elif self.prices == "cents":
            contract.energy_price_ct = rng.randint(2_401, 4_899) / 100
            contract.base_price_eur = rng.randint(801, 2_199) / 100
        if self.notice and not basic:
            contract.notice_days = rng.choice(NOTICE_DAYS)

    def terms(self, rng: random.Random) -> Terms:
        return Terms(*rng.choice(BANDS)) if self.band else Terms()


# Each list is as long as its v0.1 counterpart, so the random draws of a task stay the same.
FIRST_DE = [
    "Friederike", "Aylin", "Thorben", "Wiebke", "Cornelius", "Roswitha", "Emre", "Svenja", "Detlef",
    "Yasemin", "Hinnerk", "Annegret", "Malte", "Ottilie", "Ruven", "Kirsten", "Volker", "Gesine",
    "Bastian", "Irmgard",
]  # fmt: skip
LAST_DE = [
    "Achterberg", "Brömmelkamp", "Czerny", "Dünnebier", "Eickhoff", "Feddersen", "Grünwald",
    "Hülsmann", "Iversen", "Jankowski", "Kühnemund", "Lütkemeier", "Öztürk", "Pfannenstiel",
    "Quandt", "Rüther", "Tiedemann", "Weißgerber",
]  # fmt: skip
FIRST_EN = [
    "Abigail", "Beatrix", "Callum", "Deirdre", "Ewan", "Fiona", "Gareth", "Imogen", "Keiko",
    "Lorcan", "Nkechi", "Obinna", "Priscilla", "Rhys", "Saoirse", "Tariq", "Ulrika", "Vikram",
    "Xenia", "Zoltán",
]  # fmt: skip
LAST_EN = [
    "Abernathy", "Blackwood", "Cholmondeley", "Dimitrov", "Eriksson", "Fitzgerald", "Gupta",
    "Hargreaves", "Ibrahim", "Jovanović", "Kavanagh", "Lindqvist", "MacAllister", "Nakamura",
    "Okafor", "Papadopoulos", "Quigley", "Thistlewood",
]  # fmt: skip
STREETS = [
    "Amselstieg", "Beethovenallee", "Domplatz", "Eichendorffstraße", "Feldmark", "Hansering",
    "Im Winkel", "Kastanienallee", "Mühlendamm", "Nordwall", "Pfarrgasse", "Zum Alten Hafen",
]  # fmt: skip
CITIES = [
    ("Dresden", "010"), ("Erfurt", "990"), ("Rostock", "180"), ("Ulm", "890"),
    ("Trier", "542"), ("Bochum", "447"), ("Regensburg", "930"), ("Osnabrück", "490"),
]  # fmt: skip

# The caller's sentences, written anew. Keys and the number of variants match `customer.SAY`.
SAY: dict[Language, dict[str, list[str]]] = {
    "de": {
        "hello": ["Schönen guten Morgen,", "Servus,", "Ja, hallo,", "Grüß Gott,"],
        "with_id": [
            " bei mir steht als Kundennummer {cid}.",
            " Sie führen mich unter {cid}.",
            " es geht um das Kundenkonto {cid}.",
        ],
        "third_party": [
            " der Vertrag läuft auf {name}, ich bin {rel_de} und erledige das.",
            " ich melde mich wegen {name}. Ich bin {rel_de} und regle den Papierkram.",
        ],
        "I1": [
            " kurze Meldung vom Stromzähler: Am {day} standen da {kwh} kWh drauf.",
            " {kwh} kWh zeigt mein Zähler, nachgeschaut habe ich am {day}. Tragen Sie das ein?",
        ],
        "I2": [
            " ab jetzt will ich jeden Monat {eur} Euro überweisen statt der bisherigen Summe.",
            " setzen Sie die monatliche Zahlung für meinen Strom mal auf {eur} €.",
        ],
        "I3": [
            " wir packen gerade Kisten: Am {day} bin ich hier raus und wohne dann {address}.",
            " meine Wohnung gebe ich am {day} ab, danach finden Sie mich hier: {address}.",
        ],
        "I4_asap": [
            " ich will raus aus dem Stromvertrag, je schneller, desto besser.",
            " beenden Sie meinen Vertrag, und zwar so bald es eben geht.",
        ],
        "I4_date": [
            " mein Stromvertrag soll am {day} enden.",
            " zum {day} möchte ich bei Ihnen aussteigen.",
        ],
        "I5": [
            " ich habe die Bank gewechselt. Ab jetzt gilt {iban}, das Konto läuft auf {holder}.",
            " das Geld für den Strom soll von einem anderen Konto kommen: {iban}, gehört {holder}.",
        ],
        "I6_installment": [
            " was geht bei mir jeden Monat für Strom ab?",
            " helfen Sie mir auf die Sprünge: Welche Summe buchen Sie monatlich bei mir ab?",
        ],
        "I6_last_reading": [
            " mit welchem Zählerstand rechnen Sie bei mir gerade?",
            " was haben Sie zuletzt als Stand von meinem Zähler notiert?",
        ],
        "I6_min_term_end": [
            " ab wann bin ich nicht mehr an den Vertrag gebunden?",
            " wie lange muss ich mindestens noch bei Ihnen bleiben?",
        ],
        "I7_bill_too_high": [
            " was Sie mir da berechnet haben, ist ein Witz. Nie im Leben habe ich so viel "
            "verbraucht!",
            " ich bin stinksauer über Ihre Abrechnung, der Betrag ist völlig überzogen.",
        ],
        "I7_estimated_bill": [
            " auf der Rechnung steht ein geschätzter Wert, dabei hatte ich Ihnen den echten "
            "geschickt. Das lasse ich mir nicht gefallen.",
        ],
        "I7_double_charge": [
            " auf meinem Konto fehlt das Geld für den Strom gleich zweimal. Was soll das?",
        ],
        "give_id": ["Moment, hier steht es: {cid}.", "Das müsste {cid} sein."],
        "no_id": [
            "Puh, die Unterlagen liegen im Keller. Geht es auch so? {name} aus {postcode}.",
            "Da muss ich passen. Suchen Sie mal nach {name}, Postleitzahl {postcode}.",
        ],
        "give_birth": ["Geburtstag habe ich am {birth}.", "Auf die Welt kam ich am {birth}."],
        "give_meter": ["Auf dem Zähler steht {meter}."],
        "give_name": ["{name}, ich wohne im Bereich {postcode}."],
        "continue_yes": ["Gern, nehmen Sie mich mit in die neue Wohnung."],
        "continue_no": ["Lassen Sie mal, dort habe ich schon einen anderen Anbieter."],
        "confirm": ["Passt so.", "Richtig."],
        "switch": [
            "Oh, my German runs out here. English would be easier for me.",
            "I'm afraid I didn't get all of that. Do you speak English?",
        ],
        "repeat": ["Hm, was genau wollen Sie wissen?", "Da komme ich nicht mit."],
        "bye": ["Alles klar, dann einen schönen Tag!", "Gut, mehr brauche ich nicht. Ciao!"],
    },
    "en": {
        "hello": ["Good afternoon,", "Hey,", "Right, hello,", "Hiya,"],
        "with_id": [
            " you have me on file as {cid}.",
            " this is about account {cid}.",
            " the number on my letter is {cid}.",
        ],
        "third_party": [
            " the contract is in {name}'s name, I'm the {rel_en} and I look after these things.",
            " I'm ringing about {name}. I'm the {rel_en} and I do the paperwork.",
        ],
        "I1": [
            " quick update from the electricity meter: on {day} it said {kwh} kWh.",
            " {kwh} kWh is what my meter shows, I looked on {day}. Can you put that in?",
        ],
        "I2": [
            " from now on I want to pay {eur} euros every month instead of what I pay now.",
            " make my monthly electricity payment €{eur}, would you?",
        ],
        "I3": [
            " we're packing boxes: I'm out of here on {day} and then I live at {address}.",
            " I hand back my flat on {day}, after that you'll find me at {address}.",
        ],
        "I4_asap": [
            " I want out of my electricity contract, the sooner the better.",
            " please end my contract as early as you possibly can.",
        ],
        "I4_date": [
            " my electricity contract should end on {day}.",
            " I'd like to leave you on {day}.",
        ],
        "I5": [
            " I've switched banks. From now on it's {iban}, the account belongs to {holder}.",
            " the electricity money should come out of another account: {iban}, owned by {holder}.",
        ],
        "I6_installment": [
            " what goes out for electricity every month in my case?",
            " remind me, which amount do you collect from me monthly?",
        ],
        "I6_last_reading": [
            " which meter figure are you working with for my flat?",
            " what did you last write down for my meter?",
        ],
        "I6_min_term_end": [
            " from what date am I free to leave?",
            " how long do I have to stay with you at the very least?",
        ],
        "I7_bill_too_high": [
            " what you've charged me is a joke. There is no way I used that much!",
            " I'm furious about your bill, the amount is completely over the top.",
        ],
        "I7_estimated_bill": [
            " the bill has a guessed figure on it although I'd sent you the real one. I'm not "
            "putting up with that.",
        ],
        "I7_double_charge": [
            " the electricity money has left my account two times. What is going on?",
        ],
        "give_id": ["Hang on, here it is: {cid}.", "That should be {cid}."],
        "no_id": [
            "Ah, the paperwork is in the cellar. Can you find me like this? {name}, {postcode}.",
            "You've got me there. Try {name}, postcode {postcode}.",
        ],
        "give_birth": ["My birthday is {birth}.", "I came into the world on {birth}."],
        "give_meter": ["It says {meter} on the meter."],
        "give_name": ["{name}, I live in the {postcode} area."],
        "continue_yes": ["Sure, take me with you to the new place."],
        "continue_no": ["Leave it, I've already got another supplier there."],
        "confirm": ["That's fine.", "Right."],
        "switch": [
            "Ach, mein Englisch reicht dafür nicht. Auf Deutsch wäre es leichter für mich.",
            "Das habe ich nicht alles verstanden. Sprechen Sie auch Deutsch?",
        ],
        "repeat": ["Hm, what exactly do you want to know?", "You've lost me."],
        "bye": ["Great, have a nice day then!", "Good, I don't need anything else. Cheers!"],
    },
}
