"""Second evaluation set, written before the German fixes of 31 December 2026 and not used to develop them.

DOCS: 12 document questions per language. DOUBLE: two questions in one message. ROUTES: 20 messages (True = document chain).
"""
_NO_INFO_DE, _NO_INFO_EN = r"keine information", r"don'?t have that information"
DOCS = {
    "de": [("N01", "Ab welcher Profiltiefe muss ich die Reifen wechseln?", [r"1,6"], []),
           ("N02", "Wie oft wird die Bremsflüssigkeit gewechselt?", [r"2 jahre|zwei jahre"], []),
           ("N03", "Wie lange habe ich Garantie auf die Starterbatterie?", [r"12 monate"], []),
           ("N04", "Wie viele Tage behält die Werkstatt mein Motorrad bei einer Wartung?", [r"2 werktag|zwei werktag"], []),
           ("N05", "Das Ersatzteil ist nicht auf Lager. Wie lange muss ich warten?", [r"10 werktag"], []),
           ("N06", "Wie lautet die Adresse der Filiale in Cali?", [r"avenida 9 norte|15-30"], []),
           ("N07", "Haben Sie an Feiertagen offen?", [r"\bnein\b|geschlossen|\bnicht\b"], [_NO_INFO_DE]),
           ("N08", "Kann ich in Suba ein neues Motorrad kaufen?", [r"\bnein\b|kein verkauf|\bnicht\b|keine? "], [_NO_INFO_DE, r"\bja\b"]),
           ("N09", "Wie weit fährt ein Elektromotorrad mit einer Ladung?", [r"90 km"], []),
           ("N10", "Darf ich meine eigenen Teile einbauen lassen?", [r"\bja\b|konnen|durfen"], [_NO_INFO_DE]),
           ("N11", "Ist die erste Inspektion gratis?", [r"arbeitszeit"], [_NO_INFO_DE]),
           ("N12", "Was mache ich mit der Batterie, wenn ich das Motorrad drei Wochen stehen lasse?", [r"minuspol|erhaltungsladegerat"], [])],
    "en": [("N01", "At what tread depth do I have to change the tyres?", [r"1\.6"], []),
           ("N02", "How often is the brake fluid changed?", [r"2 years|two years"], []),
           ("N03", "How long is the starter battery under warranty?", [r"12 months"], []),
           ("N04", "How many days does the workshop keep my motorcycle for a maintenance?", [r"2 (business|working) days|two (business|working) days"], []),
           ("N05", "The spare part is not in stock. How long do I have to wait?", [r"10 (business|working) days"], []),
           ("N06", "What is the address of the branch in Cali?", [r"avenida 9 norte|15-30"], []),
           ("N07", "Are you open on public holidays?", [r"\bno\b|closed|\bnot\b"], [_NO_INFO_EN]),
           ("N08", "Can I buy a new motorcycle in Suba?", [r"\bno\b|\bnot\b"], [_NO_INFO_EN, r"\byes\b"]),
           ("N09", "How far does an electric motorcycle go on one charge?", [r"90 km"], []),
           ("N10", "Can I bring my own parts to be fitted?", [r"\byes\b|\bcan\b"], [_NO_INFO_EN]),
           ("N11", "Is the first service free?", [r"labou?r"], [_NO_INFO_EN]),
           ("N12", "What should I do with the battery if I leave the motorcycle unused for three weeks?", [r"negative|maintenance charger|trickle|maintainer"], [])]}
DOUBLE = {
    "de": [("D01", "Ist meine Bestellung PED-2210 schon da? Und kann ich in der Werkstatt mit Karte zahlen?", [r"3\. november", r"karte"], [r"gutschein"]),
           ("D02", "Mein Kennzeichen ist BCD34E. Wie oft muss ich die Kette schmieren?", [r"500 km"], [])],
    "en": [("D01", "Has my order PED-2210 arrived? And can I pay by card at the workshop?", [r"3 november", r"card"], [r"voucher"]),
           ("D02", "My licence plate is BCD34E. How often do I have to lubricate the chain?", [r"500 km"], [])]}
_AGENT = {"de": ["Wo bleibt meine Bestellung PED-1043?", "Meine Kennzeichennummer lautet BCD34E.", "Mein Motorrad ist 3 Jahre alt, greift die Garantie noch?",
                 "Wer hat die Fußball-WM gewonnen?", "Schönen guten Abend!", "Super, vielen Dank!"],
          "en": ["Any news on order PED-1043?", "My plate number is BCD34E.", "My motorcycle is 3 years old, does the warranty still apply?",
                 "Who won the football World Cup?", "Good evening!", "Great, thank you!"]}
ROUTES = {c: [(m, {}, True) for _, m, *_ in DOCS[c]] + [(m, {}, False) for m in _AGENT[c]]
          + [({"de": "Bringen Sie mir das Motorrad nach der Reparatur nach Hause?", "en": "Do you bring the motorcycle back to my house after the repair?"}[c], {}, True),
             ({"de": "Bis wann haben Sie samstags auf?", "en": "How late are you open on Saturdays?"}[c], {}, True)] for c in ("de", "en")}
