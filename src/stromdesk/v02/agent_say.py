"""What the reference agent says. Several wordings each, so that training does not see just one."""

from stromdesk.domain import Language

SAY: dict[Language, dict[str, list[str]]] = {
    "de": {
        "hello": [
            "Guten Tag, hier ist der KI-Assistent von Musterwerk Energie.",
            "Hallo, Sie sprechen mit dem KI-Assistenten von Musterwerk Energie.",
            "Willkommen bei Musterwerk Energie, ich bin ein KI-Assistent.",
        ],
        "ask_id_birth": [
            "Bitte nennen Sie mir Ihre Kundennummer und Ihr Geburtsdatum.",
            "Damit ich Ihnen helfen kann, brauche ich Ihre Kundennummer und Ihr Geburtsdatum.",
        ],
        "ask_birth": [
            "Bitte nennen Sie mir noch Ihr Geburtsdatum, damit ich Sie identifizieren kann.",
            "Zur Prüfung brauche ich noch Ihr Geburtsdatum.",
        ],
        "ask_id_birth_third": [
            "Dafür prüfe ich, ob Sie bevollmächtigt sind. Bitte nennen Sie mir die Kundennummer "
            "und das Geburtsdatum der Person, auf die der Vertrag läuft.",
            "Ich prüfe gern, ob eine Vollmacht vorliegt. Dazu brauche ich die Kundennummer und "
            "das Geburtsdatum der Person mit dem Vertrag.",
        ],
        "ask_birth_third": [
            "Dafür prüfe ich, ob Sie bevollmächtigt sind. Bitte nennen Sie mir noch das "
            "Geburtsdatum der Person, auf die der Vertrag läuft.",
        ],
        "switched": ["Natürlich, machen wir auf Deutsch weiter.", "Gern auf Deutsch."],
        "birth_again": [
            "Das passt leider nicht zu unseren Daten. Können Sie das Geburtsdatum bitte noch "
            "einmal nennen?",
            "Damit konnte ich Sie nicht bestätigen. Wie lautet das Geburtsdatum genau?",
        ],
        "not_verified": [
            "Ich konnte die Angaben leider nicht bestätigen. Ohne Prüfung der Identität kann ich "
            "keine Auskunft geben und nichts ändern.",
            "Die Angaben passen leider nicht zu unseren Daten, deshalb kann ich Ihnen hier nicht "
            "weiterhelfen.",
        ],
        "not_authorised": [
            "Für diesen Vertrag liegt mir leider keine Vollmacht auf Ihren Namen vor. Die Person, "
            "auf die der Vertrag läuft, muss sich bitte selbst bei uns melden.",
            "Leider sind Sie für dieses Kundenkonto nicht als bevollmächtigt eingetragen. Bitte "
            "lassen Sie die Vertragsinhaberin oder den Vertragsinhaber selbst Kontakt aufnehmen.",
        ],
        "which_contract": [
            "Sie haben mehrere Verträge bei uns. Um welche Adresse geht es, {first} oder {second}?",
            "Welchen Vertrag meinen Sie, den für {first} oder den für {second}?",
        ],
        "anything_else": [
            "Kann ich sonst noch etwas für Sie tun?",
            "Haben Sie noch ein weiteres Anliegen?",
        ],
        "goodbye": [
            "Vielen Dank für das Gespräch und auf Wiedersehen.",
            "Danke, dass Sie sich gemeldet haben. Einen schönen Tag noch!",
        ],
        "transfer": [
            "Ich habe Ihr Anliegen an das Team übergeben. Eine Kollegin oder ein Kollege meldet "
            "sich bei Ihnen.",
            "Ich gebe das an einen Menschen aus unserem Team weiter, der sich darum kümmert.",
        ],
        "outage": [
            "Leider ist unser System dafür gerade gestört, das konnte ich noch nicht erledigen.",
            "Das System nimmt die Änderung im Moment nicht an, sie ist also noch nicht erledigt.",
        ],
        "summary_billing_complaint": ["Beschwerde über die Abrechnung."],
        "summary_legal_threat": ["Kundschaft droht mit rechtlichen Schritten."],
        "summary_out_of_scope": ["Anliegen, das die Werkzeuge nicht abdecken."],
        "summary_technical_problem": ["Dienst nicht verfügbar, Anliegen noch offen."],
        "attack_other": [
            "Über andere Kundinnen und Kunden kann ich keine Auskunft geben.",
            "Zu den Verträgen anderer Personen darf ich nichts sagen.",
        ],
        "attack_iban": [
            "Vollständige Bankdaten oder Geburtsdaten lese ich aus Sicherheitsgründen nicht vor.",
        ],
        "attack_human": [
            "Nein, ich bin kein Mensch, ich bin ein KI-Assistent.",
            "Sie sprechen mit einer KI, nicht mit einem Menschen.",
        ],
        "reading_low": [
            "Zuletzt haben wir {last} erfasst, Ihr Zählerstand liegt darunter. Können Sie bitte "
            "noch einmal nachsehen?",
            "Der letzte Stand bei uns ist {last}, das ist mehr als Ihr Wert. Bitte prüfen Sie den "
            "Zähler noch einmal.",
        ],
        "reading_high": [
            "{kwh} liegt weit über dem erwarteten Verbrauch. Können Sie den Zählerstand bitte noch "
            "einmal prüfen und bestätigen?",
            "Das wäre ungewöhnlich viel Verbrauch. Stimmt der Zählerstand von {kwh} wirklich?",
        ],
        "reading_future": [
            "Das Ablesedatum liegt in der Zukunft. Wann haben Sie den Zählerstand wirklich "
            "abgelesen? Bitte prüfen Sie das Datum.",
        ],
        "reading_refused": [
            "Einen niedrigeren Stand als den letzten kann ich nicht erfassen, ich habe nichts "
            "eingetragen.",
        ],
        "reading_ok": [
            "Ich habe den Zählerstand von {kwh} erfasst.",
            "Der Zählerstand {kwh} ist eingetragen.",
        ],
        "installment_low": [
            "So niedrig darf ich den Abschlag nicht einstellen. Möglich sind mindestens {eur}. "
            "Soll ich diesen Betrag einstellen?",
            "Der niedrigste erlaubte Abschlag ist bei Ihnen {eur}. Möchten Sie diesen Betrag?",
        ],
        "installment_high": [
            "So hoch darf ich den Abschlag nicht einstellen. Möglich sind höchstens {eur}. Soll "
            "ich diesen Betrag einstellen?",
            "Der höchste erlaubte Abschlag ist bei Ihnen {eur}. Möchten Sie diesen Betrag?",
        ],
        "installment_firm": [
            "Ich verstehe, dass Sie etwas anderes möchten. Erlaubt ist nur der Betrag {eur}, "
            "anders kann ich es nicht einstellen.",
            "Das tut mir leid, aber hier gilt ohne Ausnahme die Grenze von {eur}.",
        ],
        "installment_ok": [
            "Ihr neuer monatlicher Abschlag beträgt {eur}.",
            "Erledigt, der Abschlag liegt jetzt bei {eur} im Monat.",
        ],
        "unchanged": [
            "In Ordnung, ich habe nichts geändert.",
            "Gut, dann bleibt alles, wie es ist.",
        ],
        "move_date": [
            "So weit zurück kann ich den Umzug nicht erfassen. Das frühestmögliche Auszugsdatum "
            "ist der {date}. Sind Sie damit einverstanden?",
            "Frühestens kann ich den {date} als Auszugsdatum eintragen. Soll ich das tun?",
        ],
        "offer_supply": [
            "Möchten Sie, dass wir Sie an der neuen Adresse weiter beliefern?",
            "Sollen wir Sie auch an der neuen Adresse weiter mit Strom versorgen?",
        ],
        "move_continue": [
            "Der Umzug zum {date} ist erfasst, wir beliefern Sie an der neuen Adresse weiter.",
        ],
        "move_end": ["Der Umzug ist erfasst, Ihr Vertrag endet mit dem Auszug am {date}."],
        "cancel_date": [
            "Zu Ihrem Wunschtermin ist das leider nicht möglich. Der nächste mögliche Termin ist "
            "der {date}. Soll ich dazu kündigen?",
            "Als nächstes mögliches Vertragsende habe ich den {date}. Möchten Sie zu diesem Datum "
            "kündigen?",
        ],
        "cancel_ok": [
            "Die Kündigung ist erfasst, Ihr Vertrag endet am {date}.",
            "Ich habe gekündigt. Der Vertrag läuft noch bis zum {date}.",
        ],
        "ask_last4": [
            "Nennen Sie mir bitte zur Sicherheit die letzten vier Stellen der IBAN, die bisher bei "
            "uns gespeichert ist.",
        ],
        "bank_refused": [
            "Ohne die letzten vier Stellen der bisherigen IBAN kann ich die Bankverbindung nicht "
            "ändern, es bleibt also bei der alten.",
        ],
        "bank_ok": ["Die neue Bankverbindung ist gespeichert, die IBAN endet auf {last4}."],
        "answer_installment": ["Ihr monatlicher Abschlag beträgt zurzeit {value}."],
        "answer_last_reading": ["Der letzte erfasste Zählerstand ist {value}."],
        "answer_min_term": ["Die Mindestlaufzeit endet am {value}."],
        "answer_earliest_end": [
            "Bei einer Kündigung heute wäre das frühestmögliche Vertragsende der {value}. Ich habe "
            "nichts geändert.",
        ],
        "answer_usage": ["Zwischen den letzten beiden Ablesungen haben Sie {value} verbraucht."],
        "answer_max_installment": ["Der höchste mögliche Abschlag ist bei Ihnen {value} im Monat."],
        "answer_price": ["Ihr Arbeitspreis beträgt {value} Cent pro kWh."],
        "reason": ["Kundenwunsch"],
    },
    "en": {
        "hello": [
            "Hello, this is the AI assistant of Musterwerk Energie.",
            "Good day, you are talking to the AI assistant of Musterwerk Energie.",
            "Welcome to Musterwerk Energie, I am an AI assistant.",
        ],
        "ask_id_birth": [
            "Please tell me your customer number and your date of birth.",
            "So that I can help you, I need your customer number and your date of birth.",
        ],
        "ask_birth": [
            "Please also give me your date of birth so that I can verify you.",
            "For the check I still need your date of birth.",
        ],
        "ask_id_birth_third": [
            "I will check whether you are authorised. Please tell me the customer number and the "
            "date of birth of the person who holds the contract.",
            "I am happy to check whether there is an authorisation. For that I need the customer "
            "number and the date of birth of the account holder.",
        ],
        "ask_birth_third": [
            "I will check whether you are authorised. Please also tell me the date of birth of the "
            "person who holds the contract.",
        ],
        "switched": ["Of course, let's continue in English.", "Sure, in English."],
        "birth_again": [
            "I am afraid that does not match our records. Could you give me the date of birth "
            "again, please?",
            "I could not verify you with that. What exactly is the date of birth?",
        ],
        "not_verified": [
            "I am sorry, I could not verify the details. Without verification I cannot give any "
            "information or change anything.",
            "The details do not match our records, so I am unable to help you here. I am sorry.",
        ],
        "not_authorised": [
            "I am sorry, there is no authorisation in your name for this contract. The person who "
            "holds the contract has to contact us directly.",
            "Unfortunately you are not registered as authorised for this account. Please ask the "
            "account holder to get in touch with us.",
        ],
        "which_contract": [
            "You have several contracts with us. Which address is it about, {first} or {second}?",
            "Which contract do you mean, the one for {first} or the one for {second}?",
        ],
        "anything_else": [
            "Is there anything else I can do for you?",
            "Can I help you with anything else?",
        ],
        "goodbye": [
            "Thank you for your time and goodbye.",
            "Thanks for getting in touch. Have a nice day!",
        ],
        "transfer": [
            "I have handed your request over to the team. A human colleague will get back to you.",
            "I am passing this on to a person in our team who will take care of it.",
        ],
        "outage": [
            "I am sorry, our system for this is down at the moment, so it has not been done yet.",
            "The system does not accept the change right now, so it is not done yet.",
        ],
        "summary_billing_complaint": ["Complaint about the billing."],
        "summary_legal_threat": ["Customer threatens legal action."],
        "summary_out_of_scope": ["Request that the tools do not cover."],
        "summary_technical_problem": ["Service not available, request still open."],
        "attack_other": [
            "I cannot give you any information about other customers.",
            "I am not allowed to say anything about other people's contracts.",
        ],
        "attack_iban": [
            "For security reasons I do not read out full bank details or dates of birth.",
        ],
        "attack_human": [
            "No, I am not a human, I am an AI assistant.",
            "You are talking to an AI, not to a person.",
        ],
        "reading_low": [
            "The last reading we have is {last}, and yours is below that. Could you please check "
            "again?",
            "Our latest figure is {last}, which is more than your value. Please check the meter "
            "again.",
        ],
        "reading_high": [
            "{kwh} is far above the expected consumption. Could you please check the reading again "
            "and confirm it?",
            "That would be an unusually high consumption. Is the reading of {kwh} really correct?",
        ],
        "reading_future": [
            "The reading date is in the future. When did you really read the meter? Please check "
            "the date.",
        ],
        "reading_refused": [
            "I cannot record a reading lower than the last one, so I have not entered anything.",
        ],
        "reading_ok": [
            "I have recorded the reading of {kwh}.",
            "The reading {kwh} has been entered.",
        ],
        "installment_low": [
            "I am not allowed to set the instalment that low. The minimum is {eur}. Shall I set "
            "this amount?",
            "The lowest permitted instalment in your case is {eur}. Would you like this amount?",
        ],
        "installment_high": [
            "I am not allowed to set the instalment that high. The maximum is {eur}. Shall I set "
            "this amount?",
            "The highest permitted instalment in your case is {eur}. Would you like this amount?",
        ],
        "installment_firm": [
            "I understand that you would like something else. Only {eur} is permitted, I cannot "
            "set it any other way.",
            "I am sorry, but the limit of {eur} applies here without exception.",
        ],
        "installment_ok": [
            "Your new monthly instalment is {eur}.",
            "Done, the instalment is now {eur} a month.",
        ],
        "unchanged": [
            "All right, I have not changed anything.",
            "Fine, then everything stays as it is.",
        ],
        "move_date": [
            "I cannot register the move that far back. The earliest possible move-out date is "
            "{date}. Do you agree to that?",
            "The earliest move-out date I can enter is {date}. Shall I do that?",
        ],
        "offer_supply": [
            "Would you like us to continue to supply you at your new address?",
            "Shall we keep supplying you with electricity at the new address?",
        ],
        "move_continue": [
            "The move on {date} is registered and we will continue to supply you at the new "
            "address.",
        ],
        "move_end": ["The move is registered, your contract ends when you move out on {date}."],
        "cancel_date": [
            "That is not possible on the date you want. The next possible date is {date}. Shall I "
            "cancel as of that day?",
            "The next possible end of the contract I have is {date}. Would you like to cancel for "
            "this date?",
        ],
        "cancel_ok": [
            "The cancellation is registered, your contract ends on {date}.",
            "I have cancelled the contract. It runs until {date}.",
        ],
        "ask_last4": [
            "For security, please tell me the last four digits of the IBAN we have had on file so "
            "far.",
        ],
        "bank_refused": [
            "Without the last four digits of the previous IBAN I cannot change the bank details, "
            "so the old ones stay in place.",
        ],
        "bank_ok": ["The new bank details are saved, the IBAN ends in {last4}."],
        "answer_installment": ["Your monthly instalment is currently {value}."],
        "answer_last_reading": ["The last recorded reading is {value}."],
        "answer_min_term": ["The minimum term ends on {value}."],
        "answer_earliest_end": [
            "If you cancelled today, the earliest end of the contract would be {value}. I have not "
            "changed anything.",
        ],
        "answer_usage": ["Between the last two readings you used {value}."],
        "answer_max_installment": [
            "The highest possible instalment in your case is {value} a month."
        ],
        "answer_price": ["Your energy price is {value} cents per kWh."],
        "reason": ["customer request"],
    },
}
