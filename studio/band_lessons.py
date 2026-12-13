"""Additional training prompts. The firmware observations are independent of prompt labels."""
import json

def lesson(key,title,hint):
    return key,dict(id=key,title=title,instruction=hint,hold=False,fingers="1111")

CONTACTS=dict([
    lesson("cursor","Zeiger bewegen","Finger locker lassen. Mit dem Unterarm einen kleinen Kreis beschreiben."),
    lesson("index","Linksklick","Handfläche unten. Daumen und Zeigefinger kurz berühren und lösen."),
    lesson("index-double","Doppelklick","Daumen und Zeigefinger zweimal schnell zusammenführen und lösen."),
    lesson("reverse","Rechtsklick","Handfläche nach oben drehen. Daumen und Zeigefinger kurz antippen."),
    lesson("index-hold","Kontextmenü","Handfläche unten. Daumen und Zeigefinger ruhig eine Sekunde zusammenhalten, dann lösen."),
    lesson("drag","Ziehen","Daumen und Zeigefinger zusammenhalten, sofort seitlich bewegen und lösen."),
    lesson("middle","Mittelfingertipp","Daumen und Mittelfinger einmal kurz berühren und lösen. Zeigefinger frei lassen."),
    lesson("middle-double","Bearbeiten","Daumen und Mittelfinger zweimal schnell antippen. Öffnet im Tastaturmodus die Bearbeitung."),
    lesson("middle-hold","Enter","Daumen und Mittelfinger 1,2 Sekunden zusammenhalten und lösen. Zeigefinger frei lassen."),
    lesson("thumb-double","Tastaturmodus","Den Daumen zweimal schnell an die Seite des Zeigefingers tippen."),
    lesson("swipe-left","Wisch links","Mit dem Daumen am Zeigefinger nach links wischen. Schließt auch das Auswahlmenü."),
    lesson("swipe-right","Wisch rechts","Mit dem Daumen am Zeigefinger nach rechts wischen."),
    lesson("game-move","Spielbewegung","Daumen und Mittelfinger halten, den Unterarm in eine Richtung neigen und nach einer halben Sekunde lösen."),
    lesson("write","Handschrift","Einen unsichtbaren Stift halten und ein kurzes Wort auf den Tisch schreiben.")
])
SCROLL={}
for key,label,how in [
    ("swipe","Daumen","Mit dem Daumen am Zeigefinger nach {} streichen."),
    ("reverse","Handfläche oben","Handfläche nach oben drehen. Daumen und Zeigefinger halten, Unterarm nach {} bewegen und lösen."),
    ("three","Drei Finger","Daumen, Zeige- und Mittelfinger gleichzeitig zusammenführen. Unterarm nach {} bewegen, dann lösen.")]:
    for direction,word in [("up","oben"),("down","unten")]:
        SCROLL.update([lesson(key+"-"+direction,label+" · "+word,how.format(word))])

COMBOS=dict([
    lesson("dictation","Diktat","Mit dem Daumen links, rechts, links wischen. Im Betrieb in einem leeren Textfeld."),
    lesson("game","Spielmodus","Mit dem Daumen in gut einer Sekunde runter, hoch, runter wischen.")
])
for code,title in [("RRL","Kopieren"),("RRM","Einfügen"),("RLR","Ausschneiden"),("RLL","Alles markieren"),
                   ("LRL","Rückgängig"),("LRR","Wiederholen"),("RLM","Faust zum Ausschneiden"),("RMR","App-Kontextmenü")]:
    actions=dict(R="Rechtsklick",L="Linksklick",M="Mittelfingertipp")
    COMBOS.update([lesson("menu-"+code,title," → ".join(actions[c] for c in code)+". Zwischen den Tipps höchstens 1,25 s.")])

SETS={"band":CONTACTS,"scroll":SCROLL,"shortcuts":COMBOS}
LENGTH={"band":3000,"scroll":2600,"shortcuts":4200}

def observe(path,start,end):
    # Read a bounded tail of the recorder journal, including actual wrist movement.
    rows=[]
    try:
        with path.open("rb") as stream:
            size=stream.seek(0,2)
            if size>2_000_000:
                stream.seek(size-2_000_000)
                stream.readline()
            else:
                stream.seek(0)
            for line in stream:
                if not line.endswith(b"\n"): continue
                row=json.loads(line)
                if start<=row["host_received_unix_ms"]<=end:
                    rows.append(row)
    except (OSError,ValueError,KeyError):
        return None
    return rows or None
