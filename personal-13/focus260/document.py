from pathlib import Path
import json
d=Path(__file__).resolve().parent
def read(n):return json.loads((d/(n+'.json')).read_bytes())
def pct(x):return f'{100*x:.2f} %'.replace('.',',')
def f(x):return f'{x:.3f}'.replace('.',',')
def pack(r):return f"{r['TP']} | {r['FP']} | {r['FN']} | {pct(r['F1'])} | {pct(r['mAP'])} | {f(r['PPL'])}"
rows=[]
base=read('all108-240')
temp=read('all108-250')
final=read('diagnostic-selective')
new=final['oof']
for title,r in [('240',base),('250',temp),('260 mit alter Bestätigung',read('all108-oof')),('260 mit selektiver Bestätigung',new)]:
    rows.append('| '+title+' | '+pack(r)+' |')
def hit(r,k):
    a=r['per_class'][k]
    return f"{a['hit']}/{a['total']}"
names={'two':'Zwei','three':'Drei','ring-tap':'Ringfinger','wiggle':'Fingerwackeln','curl-flow':'Heranwinken','extend-flow':'Wegwinken'}
tab=['| '+name+' | '+' | '.join(hit(r,k) for r in (base,temp,new))+' | '+f(new['per_class_ppl'][k])+' |' for k,name in names.items()]
ctrl=[]
for title,r in [('240',read('control-day-240')),('250',read('control-day-250')),('260 mit alter Bestätigung',read('control-day-full')),('260 mit selektiver Bestätigung',final['control_day'])]:
    ctrl.append(f"| {title} | {pack(r)} | {r['daily_FP']} | {pct(r['daily_accuracy'])} |")
v=read('verification')
assert v['parity']
t=v['compute_ms_p50_p95_p99_max']
s="""# Nelloz 260 · 13. Dezember 2026

**104 von 108 Gesten richtig erkannt.** Das ergibt 96,3 % Trefferquote bei sechs gezielt geübten Gesten. Die Version mit selektiver Bestätigung bleibt als Forschungskandidat gespeichert. Im vierminütigen Alltagsblock wären noch drei unerwünschte Befehle entstanden. Windows bleibt unverändert.

## Vergleich der 108 neuen Gesten

| Variante | Treffer | Fehlbefehle | Verpasst | Ereignis-F1 | Fenster-mAP | Gesten-PPL |
|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(rows)+"""

| Geste | 240 | 250 | 260 selektiv | PPL 260 |
|---|---:|---:|---:|---:|
"""+'\n'.join(tab)+"""

Eine „Drei“ wurde als Wegwinken erkannt, ein Ringfingertipp und zwei Fingerwackler blieben aus. Verwechslungen zählen gleichzeitig als verpasste und als falsch ausgelöste Geste. Die Trefferquote ist die Zahl korrekter Befehle geteilt durch die Zahl der vorgegebenen Gesten. Die mAP bewertet Zeitfenster einschließlich der Pausen zwischen Gesten, ohne den Alltagsblock. Bei der Perplexität sind niedrigere Werte besser.

### Aussagekraft

- Alle 108 bestätigten Gesten aus 20 Aufnahmen gingen in die endgültige Version ein. Vor einem Versuch von „Zwei“ fehlten Pakete. Der unbestätigte Versuch wurde ausgelassen und der Datenstrom danach neu angesetzt. Es waren 108 gültige Versuche vorhanden.
- Für die obige Auswertung wurden drei Modelle unabhängig von 240 aus nachtrainiert. Pro Durchlauf wurden ganze Runden mit 36, 35 oder 37 Gesten herausgehalten. Kein Auswertungsfenster der jeweiligen Runde ging ins zugehörige Training ein. Die 108 Gesten stammen aus derselben Tragesitzung. Die Variantenwahl und die nachträgliche Anpassung der Bestätigung nutzten Erkenntnisse aus diesen Aufnahmen. Das ist eine interne Diagnose ohne unabhängigen Blindtest.
- Zuerst 59 Trainingsgesten, 18 zur Auswahl und 31 für einen zeitlich späteren Vergleich. Drei Trainingsverfahren, je zwei Trainingsdauern und zwei Aktivitätsfilter. Auswahl nach Ereignis-F1 und Verlust für Gesten und Pausen. Die letzten Schichten der drei Netze wurden sechs Epochen nachtrainiert. Eingangsmerkmale und Bewegungsmodell blieben eingefroren. Ältere Gesten und sieben Minuten neuer Alltag wurden in die Trainingsmischung aufgenommen. Der erste Kandidat traf 27/31 gegenüber 27/31 für 240, mit einem zusätzlichen Fehlbefehl.
- Die Studio-Vorgaben dienen als Referenz. Die tatsächliche Ausführung wurde nicht unabhängig annotiert. Dieselben Daten wurden für Entwicklungsentscheidungen bereits mehrfach ausgewertet.

## Kontrolle mit dem endgültigen Modell

31 ältere Prüfgesten aller 13 Klassen sowie die letzten vier Minuten der elfminütigen Alltagsaufzeichnung, die nicht ins Training eingingen. Es sind 1.909 überlappende Entscheidungen im Alltagsblock. Die letzten beiden Spalten beziehen sich nur auf diesen Block. Die Fehlbefehle in der Gesamtspalte enthalten die Alltagsfehler.

| Variante | Treffer | Fehlbefehle | Verpasst | Ereignis-F1 | Fenster-mAP | Gesten-PPL | Alltagsfehler | Alltagsfenster korrekt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(ctrl)+"""

260 löste im Alltag je einmal Wegwinken, Fingerwackeln und Heranwinken aus. Ein weiterer Fehlbefehl für den kleinen Finger lag zwischen den Prüfgesten. Die Zahl der Fehlbefehle sank gegenüber 250, während die Genauigkeit auf einzelnen Alltagsfenstern zurückging. Für eine belastbare Stundenrate ist die Aufnahme zu kurz.

## Bestätigung des Fingerwackelns

Vier der fünf verpassten Versuche hatten Spitzenwerte über 0,95, scheiterten aber an der Kontextprüfung. Eine pauschal lockerere Regel ergab 19/20, verursachte auf einem älteren Alltagsblock jedoch einen zusätzlichen Fehler. Gewählt wurde eine engere Ausnahme. Ab einem Gestenwert von 0,95 reicht beim Fingerwackeln ein Kontextwert von 0,50. Sonst bleibt der Wert 0,80. Alle anderen Prüfungen bleiben erhalten. Im historischen Vergleich mit 775 Gesten stiegen die Treffer für Fingerwackeln von 44 auf 48 von 55 und die Gesamtzahl der Fehlbefehle blieb bei 41. Das prüft nur die Regel auf dem damaligen Modell.

## Technische Prüfung

"""+f"""Der separate Prozess reproduzierte auf {v['windows']} Zeitfenstern der 31 Prüfgesten die erwarteten Ereignisse. Laufzeit einschließlich Prozesskommunikation im Median {t[0]:.1f} ms, P95 {t[1]:.1f} ms. {v['over125ms']} Auswertungen überschritten 125 ms. Keine Live-Messung am Band.

## Nachweise

- [Gewichte und Prüfsummen](hashes.json), [Auswertungsprozess](worker260.py), [Bestätigung](confirm260.py)
- [Aufnahmen](focus-all-audit.json), [Aufteilung](splits.json), [Variantenvergleich](validation.json), [Filterprüfung](diagnostic-selective.json), [Paketwiedergabe](verification.json)
- [Alltagsprüfung](../rest250/audit.json), [Ausgangsmodell](../rest250/Benchmark.md), [historische Regelprüfung](prior-transfer-selective.json)

Die Auswertung lässt sich vom Ordner personal-13 aus mit der bestehenden Umgebung und den lokalen Aufnahmen wiederholen.

```powershell
.\\.venv\\Scripts\\python.exe -B focus260/prepare.py
python -B focus260/train260.py
.\\.venv\\Scripts\\python.exe -B focus260/evaluate260.py choose test
python -B focus260/refit.py
.\\.venv\\Scripts\\python.exe -B focus260/report260.py
.\\.venv\\Scripts\\python.exe -B focus260/diagnose.py
.\\.venv\\Scripts\\python.exe -B focus260/history.py
.\\.venv\\Scripts\\python.exe -B focus260/verify.py
python -B focus260/document.py
```
"""
(d/'Benchmark.md').write_text(s,encoding='utf-8')

