from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
def read(n):return json.load(open(root/(n+'.json')))
x=read('bundle');m=read('pose_scores');a=read('diversity')
stat=read('public_gate_eval')
def pct(x):return f'{100*x:.2f} %'.replace('.',',')
rows=['# Nelloz · Öffentliche EMG-Daten und persönlicher Vergleich',
'','## Datenbasis',
'','Das separate Forschungspaket enthält spezialisierte Modelle mit unterschiedlichen Eingaben. Die Datensätze haben zusammen '+str(x['source_specific_ids'])+' Personenkennungen. Eine Person kann in mehreren Quellen vorkommen. Für die 13 Gesten stammen die Bewegungsdaten aus emg2pose, nicht aus allen Quellen zusammen. Keine deiner Aufnahmen wurde zum Trainieren dieser Modelle benutzt.',
'','| Datensatz | Kennungen | Prüfpersonen | Auswertung | Ergebnis |','|---|---:|---:|---|---:|']
for tag,name in [('epn_peak','EMG-EPN-612'),('put','putEMG'),('grab','GRABMyo'),('ozdemir','Özdemir'),('meta','Meta FRL')]:
    d=read(tag);s=d.get('test',d)
    rows.append(f"| [{name}]({x['sources'][tag]}) | {d['people']} | {d.get('test_people','44 in 5 Faltungen')} | {len(d['classes'])} Klassen, "+('markierte Versuche' if tag=='epn_peak' else 'markierte Fenster')+f", Macro-F1 | {pct(s['macro_F1'])} |")
rows+=['| [emg2pose]('+x['sources']['pose']+') | 193 | 19 | 13 abgeleitete Klassen, Fenster-mAP | '+pct(m['macroAP'])+' |',
'','Für den Aktivitätsfilter kommen 90 quellenspezifische IDs aus vier weiteren Dateien hinzu. Aufteilung, Quellen und Lizenzen stehen in [bundle.json](bundle.json). Der Filter unterscheidet Aktivität von Hintergrund. Eine bewusste Befehlsabsicht wurde nie unabhängig annotiert.',
'','## Teilnehmerzahl bei gleichem Datenbudget',
'','EMG-EPN-612, sechs Durchläufe, je 14.688 markierte Aufnahmen pro Variante. Geprüft wurde auf denselben 306 anderen Personen mit insgesamt 45.900 markierten Versuchen. Der stärkste Abschnitt wird innerhalb eines bekannten Versuches gesucht. Das ist keine Live-Erkennung.',
'',f"- 51 Personen mit je 48 Beispielen pro Klasse erreichten {pct(a['mean_accuracy'][0])} Genauigkeit.",
f"- 306 Personen mit je 8 Beispielen pro Klasse erreichten {pct(a['mean_accuracy'][1])} Genauigkeit.",
f"- Differenz {a['difference']*100:.2f} Prozentpunkte, 95%-Bootstrap-Intervall über die Prüfpersonen {a['bootstrap_by_test_person_95'][0]*100:.2f} bis {a['bootstrap_by_test_person_95'][1]*100:.2f}. Das Intervall gilt für die sechs trainierten Modellpaare.",
'','Das Endmodell nutzt alle 137.700 verfügbaren gelabelten Versuche der 612 Kennungen. 45.900 Versuche ohne öffentliche Gestenbezeichnung blieben ungenutzt. Die anderen Aufgaben nutzen jeweils alle verfügbaren Personen der ausgewählten Teilmengen. Für putEMG wurde pro Person eine Serie kurzer Wiederholungen verwendet, für GRABMyo eine Auswahl aus zwei Tagen.',
'','## Öffentliches Modell mit 13 Ausgaben',
'','Die Eingabe umfasst sieben aufeinanderfolgende Schätzungen von 20 Gelenkwinkeln des vortrainierten vemg2pose. Zielwerte werden aus Bewegungsmessungen und teilweise den Aufgabenblöcken abgeleitet. Insbesondere Schnipsen, Kontakte und Winken sind Näherungen. Weder die Aufgabenbezeichnung noch die Zielwinkel werden dem Klassifikator als Merkmale gegeben.',
'','21.706 vorbereitete Aufnahmedateien wurden untersucht. 21.216 unterschiedliche nutzbare Dateien lieferten 5.099.275 ausgewählte Fenster. Bei den übrigen fehlten verwertbare Fenster oder es handelte sich um eine der 78 Dubletten. 158 Personen dienten dem Training, 14 der Schwellenwahl und 19 der Auswertung. Zwei Kennungen mit identischen Aufnahmen über Splitgrenzen hinweg wurden aus der Auswertung entfernt. Die Daten waren bereits in früheren Projekttests in Gebrauch. Nach dem Vergleich wurde das Modell mit allen 193 Kennungen neu trainiert.',
'','| Bewegung | AP | Prüfpersonen mit positiven Fenstern |','|---|---:|---:|']
for k,v in m['classes'].items():rows.append(f"| {k} | {pct(v['AP'])} | {v['positive_people']} |")
rows+=['','## Übertragung auf dein Armband',
'','Offline-Wiedergabe mit 8 Kanälen, 2048 auf 2000 Hz, interpolierte Elektroden, Verstärkungsfaktor 0,20 und keine Drehung. Diese Hardwareannahmen sind unkalibriert. Die 31 persönlichen Gesten und 298,7 Sekunden Alltag flossen nur in die Auswertung ein. Gezählt werden Modellausgaben vor der Windows-Steuerung.',
'','| Öffentliche Variante | Treffer von 31 | Unbeabsichtigte Ausgaben im Alltagsblock |','|---|---:|---:|']
for k,v in stat.items():rows.append(f"| Aktivitätsschwelle und Bestätigungsfenster {k} | {v['TP']} | {v['daily_FP']} |")
rows+=['','## Persönliche Drei-Stufen-Variante',
'','Aktivitätsfilter, persönlicher Klassifikator, zeitliche Bestätigung mit zusätzlicher Verlaufskontrolle für Fingerwackeln. Die schnelle Variante wurde nach ersten Auswertungen ergänzt. Ihre Werte sind explorativ. Das aktuelle Modell wurde schon mit der letzten Alltagsaufnahme trainiert. Für Fehlalarme wurden daher Modellstände verwendet, die diesen Block noch nicht kannten.',
'','| Prüfaufbau | Variante | Treffer | Fehlalarme im Alltagsblock | Event-F1 inkl. vorhandener Alltagsabschnitte |','|---|---|---:|---:|---:|']
v=read('../three_stage/variants_results')
for tag,label in [('transfer','Runde 80, andere Sitzungen'),('nodaily','Runde 100 ohne letzten Alltagsblock, gleiche Sitzung'),('current','Runde 100, nur Gestenprüfung')]:
    for k in ['baseline','primary','rapid']:
        d=v[tag][k]
        rows.append(f"| {label} | {k} | {d['TP']}/{d['TP']+d['FN']} | "+(str(d['daily_FP']) if d['daily_seconds'] else 'nicht messbar')+f" | {pct(d['F1'])} |")
rows+=['','Beide Alltagstests verwenden denselben knapp fünfminütigen Block und dürfen nicht addiert werden. Für eine belastbare Fehlalarmrate über längere Zeit reichen sie nicht. Die 31 Gesten im kleinen Test wurden bereits früher geprüft. Die 775 Gesten im Sitzungstransfer umfassen die neuen regulären und freien Runden ohne den als fehlerhaft gemeldeten Versuch.',
'','Keine Variante ist in Windows aktiviert worden. Die Modelle sind Forschungsartefakte mit unterschiedlichen Sensoranforderungen. Quellenlizenzen beachten, besonders die nichtkommerzielle Lizenz von emg2pose.']
(root/'Vergleich.md').write_text('\n'.join(rows),encoding='utf-8')
print('report',len(rows))
