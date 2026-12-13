from pathlib import Path
import json,csv
out=Path(__file__).resolve().parent
r=json.load(open(out/'band_scores.json'))
names=['Zeigen','Peace','Faust','Hand öffnen','Eins','Zwei','Drei','Kleiner Finger','Ringfinger','Schnipsen','Finger wackeln','Heranwinken','Wegwinken']
models={'public_only':'Öffentlich','baseline':'Persönlich · bisher','rapid':'Persönlich · schnell','primary':'Persönlich · ausgewogen','adaptive':'Persönlich · adaptiv','strict':'Persönlich · streng','public_no_gate':'Öffentlich · ohne Filter','public_65':'Öffentlich · 0,65 / 3','public_80':'Öffentlich · 0,80 / 4','public_90':'Öffentlich · 0,90 / 5'}
def pc(x):return '–' if x is None else ('%.2f %%'%(100*x)).replace('.',',')
def ticks(v):return '– | –' if not v else str(round(v[0]))+' | '+str(round(v[1]))
s=['# Nelloz · Modellvergleich auf deinen Armbanddaten','',
'**Meine Wahl für deinen Alltag ist die ausgewogene persönliche Variante.** Bei 31 Prüfgesten geht ein Treffer gegenüber der schnellen Variante verloren. Die ausgewogene Variante reduziert im letzten zurückgehaltenen Alltagsblock die Fehlalarme von sieben auf vier. Für möglichst viele Treffer ist die schnelle Variante stärker. Für andere Personen gibt dieser Vergleich keine Erfolgsprognose.',
'','## Was gemessen wurde','','Alle Vergleiche hier verwenden ausschließlich deine vorhandenen Aufnahmen am rechten Handgelenk. Es gab weder neues Training noch eine Änderung der aktiven Steuerung. Öffentlich bezeichnet das ausschließlich mit öffentlichen Daten trainierte 13-Klassen-System mit Aktivitätsfilter 0,50 und zwei Bestätigungen. Die weiteren öffentlichen Spezialmodelle haben andere Sensoren, Gesten und Eingabeformate und sind keine alternativen 13-Klassen-Decoder.',
'','- Treffer bedeutet die erste passende Meldung innerhalb von 2,125 Sekunden nach der Aufforderung. Eine falsche Klasse zählt als verpasster Versuch und als Fehlalarm. Die Anzeigezeiten sind keine Messung des Bewegungsbeginns.',
'- Präzision ist der Anteil richtiger Meldungen. Recall ist der Anteil der getroffenen Versuche. Event-F1 fasst beides zusammen. Makro-F1 gewichtet alle 13 Gesten gleich. P50 und P95 messen die Zeit ab dem Studio-Signal für richtige Meldungen, einschließlich der Reaktion des Menschen.',
'- Fenster-mAP misst die Rangfolge der Klassenscores vor der Befehlsentscheidung. Gleiche gültige Zeitpunkte alle 125 ms, jeweils letzte bereits verfügbare Schätzung. Die persönlichen Varianten teilen sich die gleichen Klassenscores. Die beiden Systeme entscheiden in ihrem eigenen Takt von 64 bzw. 125 ms. Die Alltagsaufnahmen wurden in den Gestentabellen ausgeklammert.',
'- Es sind bekannte historische Aufnahmen und teilweise explorativ ausgewählte Einstellungen. Keine neuen Blindtests. Fehlalarme sind Detektorausgaben vor Windows, keine gezählten Betriebssystemaktionen. Intervalle mit verworfenen Gesten werden ausgelassen. Die fehlerhafte Kleinfingeraufnahme ist ausgeschlossen.',
'- Das öffentliche Modell verwendet eine unkalibrierte Übertragung von acht Elektroden auf 16, 2.048 auf 2.000 Hz, Faktor 0,20, keine Rotation. Sein Ergebnis bewertet diese konkrete Verarbeitungskette am Band. Weder ein Modellfehler noch die Sensoranpassung allein ist damit als Ursache belegt.']
cases={'current':('31 Prüfgesten · Stand Runde 100','Zwei frühere Prüfsitzungen, getrennt vom Training. Keine unabhängigen Alltagsdaten für das vollständig trainierte Modell.'),'transfer':('775 Gesten · neue Sitzungen nach Runde 80','Stand Runde 80, damit die späteren 260 regulären und 515 freien Gesten beim Training unbekannt waren. Andere Sitzungen derselben Person. Die fünf Minuten Alltag sind dieselben wie im folgenden Vergleich.'),'nodaily':('31 Prüfgesten und knapp fünf Minuten Alltag · Runde 100 ohne letzten Alltagsblock','Der letzte Alltagsblock war für beide unbekannt. Das persönliche Modell hat andere Gesten aus derselben Bandsitzung im Training gesehen. Die 31 Prüfgesten sind dieselben wie in der ersten Tabelle.'),'dev':('65 Gesten · historische Entwicklung','Stand Runde 75. Diese Daten dienten zur Wahl der persönlichen Einstellungen und sind keine unabhängige Bestätigung.')}
with (out/'Klassen.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f,delimiter=';');w.writerow(['Prüfung','Modell','Geste','Treffer','Fehlalarme','Verpasst','Präzision','Recall','F1','AP vor Entscheidung'])
 for tag,(title,note) in cases.items():
    c=r[tag];ap=c['window_AP']['gestures']
    s+=['','## '+title,'',note,'','Fenster-mAP über 13 Klassen liegt bei '+pc(ap['public_only']['mAP'])+' öffentlich und '+pc(ap['personal']['mAP'])+' persönlich.','','| Modell | Treffer | Fehlalarme | Verpasst | Präzision | Recall | Event-F1 | Makro-F1 | P50 ms | P95 ms |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,n in models.items():
        a=c['models'][k]['gestures']
        s.append(f"| {n} | {a['TP']} | {a['FP']} | {a['FN']} | {pc(a['precision'])} | {pc(a['recall'])} | {pc(a['F1'])} | {pc(a['macro_F1'])} | {ticks(a['latency'])} |")
        for (key,j),name in zip(a['classes'].items(),names):
            w.writerow([tag,n,name,j['TP'],j['FP'],j['FN'],pc(j['precision']),pc(j['recall']),pc(j['F1']),pc(ap['public_only' if k.startswith('public') else 'personal']['classes'][key])])
    if c['seconds']['daily']:
        s+=['','### Alltag separat · '+str(c['seconds']['daily']).replace('.',',')+' Sekunden','','| Modell | Fehlalarme | Ausgelöste Gesten | Event-F1 inkl. Alltag |','|---|---:|---|---:|']
        lookup=dict(zip(ap['personal']['classes'],names))
        for k,n in models.items():
            a=c['models'][k];d=a['daily']
            s.append(f"| {n} | {d['FP']} | "+(', '.join(lookup[j]+' × '+str(v) for j,v in d['errors'].items()) or '–')+f" | {pc(a['all']['F1'])} |")
    s+=['','### Gesten einzeln · Treffer / Fehlalarme','','| Geste | Versuche | Öffentlich | Bisher | Schnell | Ausgewogen |','|---|---:|---:|---:|---:|---:|']
    for name,key in zip(names,ap['personal']['classes']):
        vals=[c['models'][k]['gestures']['classes'][key] for k in ['public_only','baseline','rapid','primary']]
        s.append(f"| {name} | {vals[0]['TP']+vals[0]['FN']} | "+' | '.join(str(v['TP'])+' / '+str(v['FP']) for v in vals)+' |')
s+=['','[Alle Klassen als CSV](Klassen.csv) · [Metriken und Verwechslungsmatrizen](band_scores.json) · [Einzelereignisse](band_events.json)']
(out/'Bandvergleich.md').write_text('\n'.join(s),encoding='utf-8')
print(len(s),len((out/'Klassen.csv').read_text(encoding='utf-8-sig').splitlines()))
