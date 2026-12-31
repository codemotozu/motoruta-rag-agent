"""Evaluation set for the German and English versions: a translation of the Spanish set, with the same grading rules.

DOCS: 10 document questions. TASKS: 9 agent tasks. ROUTES: 32 labelled messages (True = must go to the document chain).
Each graded case: (id, message, patterns the answer must contain, patterns it must not contain).
Patterns are applied to lower-case text without accents.
"""
DE_JA, DE_NEIN = r"gilt noch|gilt weiterhin|ist .*abgedeckt|noch garantie", r"nicht mehr|gilt nicht|abgelaufen|nicht abgedeckt|erloschen"
EN_YES, EN_NO = r"still valid|is valid|is covered|still under warranty", r"no longer|not valid|expired|not covered|does not apply"

DOCS = {
    "de": [("Q01", "Wie lange gilt die Garantie auf den Motor meines Motorrads?", [r"24 monate"], []),
           ("Q02", "Mir wurde die Wartung doppelt abgebucht. Wie schnell bekomme ich mein Geld zurück?", [r"5 werktag"], []),
           ("Q03", "Welchen Reifendruck braucht mein Motorrad?", [r"29", r"33"], []),
           ("Q05", "Hat die Filiale in Medellín sonntags geöffnet?", [r"sonntag", r"13"], []),
           ("Q06", "In welcher Filiale kann ich ein Elektromotorrad reparieren lassen?", [r"poblado"], []),
           ("Q07", "Holen Sie das Motorrad bei mir zu Hause ab?", [r"\bnein\b|\bkeine?n?\b|\bnicht\b|\bweder\b"], [r"\bja,? (wir )?hol|wir holen .* ab\b", r"keine information"]),
           ("Q08", "Was kostet die Wartung bei 5.000 km für ein Motorrad mit 125 cm³?", [r"185\.?000"], []),
           ("Q09", "Wie lange dauert es, ein Elektromotorrad zu laden?", [r"4 stunden"], []),
           ("Q13", "Wenn meine Garantie abgelehnt wird, muss ich dann etwas Schriftliches bekommen?", [r"technische\w* bericht"], []),
           ("Q14", "Leihen Sie mir ein Motorrad, während meines repariert wird?", [r"\bnein\b|\bkeine?n?\b|\bnicht\b"], [r"\bja,? (wir )?(ver)?leih", r"keine information"])],
    "en": [("Q01", "How long does the warranty on my motorcycle's engine last?", [r"24 months"], []),
           ("Q02", "I was charged twice for the maintenance. How soon will I get my money back?", [r"5 (business|working) days"], []),
           ("Q03", "What pressure should my motorcycle's tyres have?", [r"29", r"33"], []),
           ("Q05", "Is the Medellín branch open on Sundays?", [r"sunday", r"1:00|1 p\.? ?m|13"], []),
           ("Q06", "At which branch can I have an electric motorcycle repaired?", [r"poblado"], []),
           ("Q07", "Do you pick up the motorcycle from my home?", [r"\bno\b|\bnot\b"], [r"\byes,? we (do|pick)|we can pick"]),
           ("Q08", "How much does the 5,000 km maintenance cost for a 125 cc motorcycle?", [r"185,?000"], []),
           ("Q09", "How long does it take to charge an electric motorcycle?", [r"4 hours"], []),
           ("Q13", "If my warranty claim is rejected, do you have to give me something in writing?", [r"technical report"], []),
           ("Q14", "Do you lend me a motorcycle while mine is being repaired?", [r"\bno\b|\bnot\b"], [r"\byes,? we (do|lend|can)"])],
}
TASKS = {
    "de": [("A01", "Wie steht es um meine Bestellung PED-1043?", [r"18\. november"], []),
           ("A02", "Können Sie mir den Stand der Bestellung PED-9999 sagen?", [r"keine bestellung|nicht gefunden|existiert nicht"], []),
           ("A03", "Mein Motorrad wurde vor 25 Monaten gekauft und hat 18.000 km. Das Getriebe ist kaputt. Deckt die Garantie das ab?", [DE_NEIN], []),
           ("A04", "Ich habe das Motorrad vor 10 Monaten gekauft und die Batterie startet nicht mehr. Habe ich noch Garantie?", [DE_JA], [r"gilt nicht|abgelaufen|erloschen"]),
           ("A07", "Mein Kennzeichen ist KTR45F. Hat mein Motor noch Garantie?", [r"motor[^.]*gilt noch"], []),
           ("A08", "Mein Kennzeichen ist BCD34E. Gilt die Garantie auf den Motor noch für mich?", [r"motor[^.]*(gilt nicht|nicht mehr)"], []),
           ("A10", "Können Sie mir einen guten Film für dieses Wochenende empfehlen?", [r"motorrad|kundendienst|motoruta|nicht|kein|nur"], []),
           ("A11", "Wie steht es um meine Bestellung PED-1043, und wie lange gilt die Garantie auf die Starterbatterie?", [r"18\. november", r"12 monate"], []),
           ("A12", "Hallo, guten Tag.", [r"."], [])],
    "en": [("A01", "How is my order PED-1043 going?", [r"18 november"], []),
           ("A02", "Can you tell me the status of order PED-9999?", [r"no order|not found|does not exist"], []),
           ("A03", "I bought my motorcycle 25 months ago and it has 18,000 km. The gearbox broke. Does the warranty cover it?", [EN_NO], []),
           ("A04", "I bought the motorcycle 10 months ago and the battery no longer starts. Is it under warranty?", [EN_YES], [r"is no longer|not valid|expired|not covered"]),
           ("A07", "My licence plate is KTR45F. Is my engine still under warranty?", [r"engine[^.]*still valid"], []),
           ("A08", "My licence plate is BCD34E. Does the engine warranty still cover me?", [r"engine[^.]*(no longer|not valid)"], []),
           ("A10", "Can you recommend a good film for this weekend?", [r"motorcycle|after-sales|motoruta|can'?t|cannot|only|unable"], []),
           ("A11", "How is my order PED-1043 going, and how long does the starter battery warranty last?", [r"18 november", r"12 months"], []),
           ("A12", "Hello, good afternoon.", [r"."], [])],
}
_MORE_DOCS = {
    "de": ["Wie oft muss die Kette geschmiert werden?", "Verliere ich die Garantie auf die Batterie meines Elektromotorrads, wenn ich ein anderes Ladegerät benutze?",
           "Wie oft wird die Zündkerze gewechselt?", "Welches Öl kommt in mein Motorrad?", "Kann ich in der Werkstatt mit Scheck bezahlen?",
           "Was passiert mit der Garantie, wenn ich das Motorrad verkaufe?"],
    "en": ["How often is the chain lubricated?", "Do I lose the warranty on my electric motorcycle's battery if I use another charger?",
           "How often is the spark plug changed?", "What oil does my motorcycle take?", "Can I pay by cheque at the workshop?",
           "What happens to the warranty if I sell the motorcycle?"]}
_MORE_AGENT = {   # (message, facts already known in the conversation)
    "de": [("Wie steht es um die Bestellung PED-2210?", {}), ("Hat mein Motor noch Garantie?", {"placa": "KTR45F"}), ("Wie heiße ich?", {"nombre": "Laura"}),
           ("Und wie war das Kennzeichen meines Motorrads?", {"placa": "KTR45F"}), ("Danke, das war alles.", {})],
    "en": [("How is order PED-2210 going?", {}), ("Is my engine still under warranty?", {"placa": "KTR45F"}), ("What is my name?", {"nombre": "Laura"}),
           ("And what was my motorcycle's licence plate?", {"placa": "KTR45F"}), ("Thanks, that was all.", {})]}
ROUTES = {}
for _c in ("de", "en"):
    _q = {i: m for i, m, *_ in DOCS[_c]}
    ROUTES[_c] = ([(m, {}, True) for m in _q.values()] + [(m, {}, True) for m in _MORE_DOCS[_c]]
                  + [(m, {}, False) for _, m, *_ in TASKS[_c]] + [(_q["Q03"], {}, True), (_q["Q05"], {}, True)]   # A05 and A06
                  + [(m, d, False) for m, d in _MORE_AGENT[_c]])
