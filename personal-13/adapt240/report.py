from pathlib import Path
import numpy as np,json,hashlib
d=Path(__file__).parent
def read(name):return json.loads((d/(name+'.json')).read_bytes())
def pct(x):return f'{100*x:.2f}'.replace('.',',')+' %'
def fmt(x):return f'{x:.3f}'.replace('.',',')
def fetch(tag,name):return read(tag+'-'+name)
def paired(tag):
    a,b=[fetch(tag,k) for k in ('230','240')]
    keys=sorted({e['run'] for e in a['events']+b['events'] if not e.get('everyday')})
    def summary(r):
        z=[]
        for key in keys:
            events=[e for e in r['events'] if e['run']==key and not e.get('everyday')]
            z.append([sum(e['predicted']==e['actual'] for e in events),sum(e['actual']!=13 for e in events)])
        return np.array(z)
    x,y=map(summary,(a,b))
    assert np.array_equal(x[:,1],y[:,1]) and x[:,1].sum()==a['TP']+a['FN']
    i=np.random.default_rng(240).integers(len(keys),size=(10000,len(keys)))
    delta=(y[:,0]-x[:,0])[i].sum(1)/x[:,1][i].sum(1)
    return dict(runs=len(keys),change_pp=100*(y[:,0]-x[:,0]).sum()/x[:,1].sum(),ci95_pp=np.quantile(delta*100,[.025,.975]).tolist())
ci={t:paired(t) for t in ('transfer','test')}
print(ci)
(d/'paired.json').write_text(json.dumps(ci,indent=2))
doc=['# Nelloz 240 · Persönliche Gestenerkennung','',
'**Das neue Modell erkennt mehr Gesten.** Im großen Vergleich kamen 60 korrekte Erkennungen hinzu. Die Fehlmeldungen während der Gestenübungen sanken von 57 auf 40. Im Alltagsblock kam eine zusätzliche Fehlmeldung dazu. In Windows bleibt vorerst Nelloz 230 aktiv.','',
'## Auswertung vor den Windows-Schutzprüfungen','',
'| Aufnahme | Modell | Treffer | Trefferquote | F1 Gesten | mAP | Perplexity Gesten | Fehlmeldungen Gesten | Fehlmeldungen Alltag |',
'|---|---|---:|---:|---:|---:|---:|---:|---:|']
for tag,title in [('test','Neue Sitzung'),('transfer','Zwei ältere Sitzungen'),('full','Separate Prüfung'),('nodaily','Zusatzprüfung')]:
    for k in ('230','refit','240'):
        v=fetch(tag,k)
        n=v['TP']+v['FN']
        daily=v['daily_FP'] if v['daily_accuracy']!=None else '–'
        label='Nur nachtrainiert' if k=='refit' else k
        doc.append(f"| {title} | {label} | {v['TP']}/{n} | {pct(v['recall'])} | {pct(v['gesture_F1'])} | {pct(v['mAP'])} | {fmt(v['PPL'])} | {v['FP']-v['daily_FP']} | {daily} |")
doc+=['','Die erste Auslösung bis 2,125 Sekunden nach dem Studioton zählt. Verwechslungen zählen als Fehlmeldung und als verpasste Zielgeste. F1 und mAP in der Tabelle beziehen sich auf die Gestenprüfung. Die Perplexity bezieht sich auf beschriftete Gestenfenster, kleinere Werte sind besser. Die tatsächliche Ausführung in Windows hängt zusätzlich von Fingerkontakt, Handlage und Auswahl ab.','',
'## Alle 13 Gesten auf 775 älteren Versuchen','',
'| Geste | 230 | 240 | Trefferquote 240 | Perplexity 230 | Perplexity 240 |',
'|---|---:|---:|---:|---:|---:|']
a,b=[fetch('transfer',k) for k in ('230','240')]
names=['Zeigen','Peace','Faust','Hand öffnen','Eins','Zwei','Drei','Kleiner Finger','Ringfinger','Schnipsen','Finger wackeln','Heranwinken','Wegwinken']
for label,k in zip(names,b['per_class']):
    m=a['per_class'][k];v=b['per_class'][k];n=v['total']
    doc.append(f"| {label} | {m['hit']}/{n} | {v['hit']}/{n} | {pct(v['hit']/n)} | {fmt(a['per_class_ppl'][k])} | {fmt(b['per_class_ppl'][k])} |")
doc+=['','## Alltag und Grenzen','',
'Ein einziger zurückgehaltener Alltagsblock von 298,625 Sekunden wurde in zwei verschiedenen Trainingskonfigurationen wiederverwendet. Im Vergleich auf getrennten Sitzungen stieg der Anteil korrekt als Alltag erkannter Fenster von 92,13 % auf 96,27 %. Ein Schnipsen wurde fälschlich gemeldet. In der Zusatzprüfung flossen andere Gesten derselben Sitzung ins Training ein. 240 erzeugte viermal Heranwinken, einmal Fingerwackeln und einmal Schnipsen. Die Fehlmeldungen sind Vorschläge des Erkenners. Aus dem Signal lässt sich die tatsächliche Tätigkeit dabei nicht bestimmen. Es gibt keine belastbare Fehlerrate pro Stunde.','',
'Eine zusätzliche Bestätigung durch das Vorgängermodell kostete 13 Treffer im großen Test und ließ dort die eine Alltagsfehlmeldung bestehen. Die Variante bleibt ein Versuch.','',
'**Vorschlag für weitere Aufnahmen.** Drei Blöcke von je drei Minuten. Erst Tastatur und Touchpad, dann normales Greifen und Handy, abschließend Gehen, Hinsetzen und Ruhe. Handfläche zwischendurch natürlich drehen, Finger beugen und strecken. Keine absichtlichen Befehle. Den dritten Block nach neuem Anlegen des Bands getrennt für die Auswertung aufheben. Das ist eine Startempfehlung, die optimale Dauer ist noch offen.','',
'## Datengrundlage und Reproduzierbarkeit','',
'Von 765 bestätigten Versuchen wurden „Zwei“ an Position 242 und das letzte Schnipsen vor 325 an Position 323 aus dem ersten freien Plan ausgeschlossen. Die neun unbestätigten Abschnitte innerhalb bestätigter Runden wurden ebenfalls abgeschnitten. Alle 763 genutzten Fenster waren eindeutig und ohne Paketlücke. Der höchste Anteil abgeschnittener Signalwerte auf einem Kanal betrug 0,47 %. Die Rohdaten bleiben erhalten.','',
'Für den Pilotversuch wurden ganze Aufnahmen innerhalb der neuen Sitzung aufgeteilt. 381 zusätzliche Gesten dienten dem Lernen, 96 der Auswahl aus 216 Einstellungen, 286 dem Vergleich. Die drei neuronalen Netze und das Bewegungsmodul wurden je 18 Epochen trainiert. Der Ruhefilter aus 230 blieb eingefroren. Für die ältere Vergleichsreihe wurden die zwei früheren Testsitzungen ausgeschlossen. Die vollständige Variante hat 2.891 Trainingsgesten und wurde auf 31 separat gespeicherten Gesten geprüft. Die historischen Prüfungen sind bereits bekannt.','']
for t,n in [('test',286),('transfer',775)]:
    lo,hi=ci[t]['ci95_pp']
    doc.append(f"Bei {n} Gesten betrug die Änderung der Trefferquote {ci[t]['change_pp']:+.2f} Prozentpunkte. Das 95-%-Intervall über 10.000 paarweise Ziehungen ganzer Aufnahmeabschnitte lag bei {lo:+.2f} bis {hi:+.2f} Prozentpunkten.")
doc+=['','Die Intervalle beschreiben die Streuung innerhalb der vorhandenen Aufnahmen. Die Daten stammen von einer Person.','',
'Die Paketwiedergabe reproduzierte alle 1.246 Fenster und die Ereignisliste der separaten Prüfung. Während gleichzeitig Modelle trainierten, lag die Rechenzeit inklusive Prozesskommunikation im Median bei 57,6 ms und im 95. Perzentil bei 79,3 ms. Das Zeitbudget von 125 ms wurde nie überschritten. Die Zeit vom Studioton bis zum Treffer enthält die menschliche Reaktionszeit.','',
'[Rohdatenprüfung](manifest.json) · [Aufteilung](splits.json) · [Einstellungen](policy.json) · [Paarweiser Vergleich](paired.json) · [Paketprüfung](verification.json) · [Modell](worker240.py) · [Prüfsummen](hashes.json)','',
'Für eine Wiederholung in einer separaten Kopie aus dem Verzeichnis personal-13 mit Python 3.13 aus .venv zuerst prepare.py und baseline.py in adapt240 ausführen. Für train.py und motion.py Python 3.14 mit den Argumenten pilot full nodaily transfer verwenden. Danach in .venv study.py mit select dev test full transfer nodaily sowie consensus.py und report.py ausführen. verify.py prüft das exportierte Modell gegen die gespeicherten Prüfsummen.']
(d/'Benchmark.md').write_text('\n'.join(doc)+'\n',encoding='utf8')

