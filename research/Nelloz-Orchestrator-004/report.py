"""Write a compact machine-readable ledger and German research report."""
from prepare import *
def number(x,n=2):
    if x is None:return '–'
    return f'{x:,.{n}f}'.replace(',','@').replace('.',',').replace('@','.')
def pct(x):
    return number(x*100)+' %' if x is not None else '–'
def main():
    conf=read('locked.json');best=conf['best_new'];ref=conf['best_reference']
    test=read('test_results.json');val=read('validation_results.json')
    checks=read('checks.json');split=checks['split']
    unc=read('uncertainty.json')
    personal=read('band_replay.json');pilot=read('historical_pilot.json')
    probe=read('personal_result.json')
    assert probe['protocol_sha256']==sha(OUT/'personal_protocol.json')
    assert probe['probe_sha256']==sha(OUT/'personal_probe.npz')
    stream=read('stream_check.json')
    limits=read('test_budgets.json');dev=read('validation_budgets.json')
    target=read('protocol.json')['threshold']
    result=test[best];ap=result['AP']
    per_class={k:dict(AP=v,baseline_AP=test[ref]['AP'][k],positive_frames=read('test.json')['counts'][i],**result['events']['per_class'][k])
               for i,(k,v) in enumerate(ap.items())}
    passed=sum(v>=target for v in ap.values())
    diff=result['mAP']-test[ref]['mAP']
    names=list(test)
    status='reached_proxy_only' if passed==len(POSES) else 'target_not_met'
    table={k:dict(parameters=v['parameters'],validation_mAP=val[k]['mAP'],test_mAP=v['mAP'],
                 historical_pilot_mAP=pilot['models'][k]['mAP'],**{a:b for a,b in v['events'].items() if a!='per_class'})
           for k,v in test.items()}
    for k,path in read('frozen.json')['historical'].items():
        assert path==sha(Path(test[k]['checkpoint']))
    assert sha(TEACHER/'model.safetensors')==read('frozen.json')['teacher']
    assert all(sha(OUT/(k+'.pt'))==conf['hashes'][k] for k in conf['stages'])
    assert conf['results_sha256']==sha(OUT/'validation_results.json')
    assert conf['extension_sha256']==sha(OUT/'extension.json')
    assert conf['protocol_sha256']==sha(OUT/'protocol.json')
    files=sorted(p.name for p in OUT.iterdir() if p.suffix in ('.py','.pt','.json','.npz','.npy','.bin','.log','.md') and p.name!='report.json')
    write('report.json',dict(task='NELLOZ_004_scale',status=status,goal=target,all_classes_at_goal=passed==13,classes_at_goal=passed,
          physical_13_class_mAP=None,selected_on_validation=best,reference_on_validation=ref,model_file=str(OUT/'Nelloz-004.pt'),
          improvement_absolute=diff,remaining_to_macro_target=target-result['mAP'],checks=checks,
          uncertainty=unc['paired_improvement'],experiments=table,per_class=per_class,stream_test=stream,
          selected_band_subset=personal['models'][best],personal_probe=probe,budget_details='test_budgets.json',
          limitations=['Historical, partially cached emg2pose archive. Proxy targets and tracking-valid bins only.',
                       'Historical teacher and prior test exposure. Validation-only selection in this run.',
                       'Different training pool and features from the older heads. S, M and L have matched data budgets.',
                       'Personal replay includes rest, fist and opening only. No independent physical events for the 13 gestures.'],
          artifacts=files,production_files_modified=False))
    h=unc['paired_improvement']
    ci=('[%s bis %s]'%tuple(number(100*v) for v in h['approximate_normal_95'])) if h else 'nicht verfügbar'
    lines=[
        '# Nelloz 004 · Gestenerkennung im fortlaufenden Signal',
        '',
        f'**{best} erreicht {pct(result["mAP"])} mAP. {passed} von 13 Gesten erreichen 96 % AP.**',
        '',
        f'Das anhand der Validierung ausgewählte Modell liegt im historischen Test um {number(diff*100)} Prozentpunkte über {ref}. '
        f'Das ungefähre 95-%-Intervall für den Unterschied beträgt {ci} Prozentpunkte. Für diese Schätzung wurde nacheinander jede Testperson ausgelassen.',
        '',
        '## Vergleich unter gleichen Testbedingungen','',
        '| Modell | Parameter im Gestenkopf | Validierung | Test | Ereignis-F1 | Fehlaktivierungen/h | Alter Pilot |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k,r in table.items():
        lines.append(f'| {k} | {number(r["parameters"],0)} | {pct(r["validation_mAP"])} | {pct(r["test_mAP"])} | {pct(r["F1"])} | {number(r["false_activations_per_hour"],1)} | {pct(r["historical_pilot_mAP"])} |')
    lines+=['',
       'S0 ist der historische Vergleich aus Aufgabe 003. Die Referenz 12k stammt aus einem früheren Zwischenlauf. S, M und L nutzen dieselben Trainingsfenster und drei Durchläufe. Bei ihnen ändern sich Breite und Tiefe des Gestenkopfs. Gegenüber den älteren Modellen haben sich auch Datenmenge und Eingangssignale geändert.',
       '',
       'ML und SML mitteln die Vorhersagen der jeweiligen Stufen. SML-stable glättet längere Gesten über die letzten drei Zeitschritte. Alle Varianten verwenden denselben eingefrorenen Pose-Schätzer. Die Anzahl der Parameter bezieht sich auf den trainierten Teil.',
       '',
       '## Gesten im Test','',
       '| Geste | Positive Fenster | AP bisher | AP neu | Treffer | Fehlalarme | Verpasst |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for k,d in per_class.items():
        lines.append(f'| {k} | {number(d["positive_frames"],0)} | {pct(d["baseline_AP"])} | {pct(d["AP"])} | {d["TP"]} | {d["FP"]} | {d["FN"]} |')
    lines+=['','Die mAP mittelt die Average Precision über alle 13 Gesten auf fortlaufenden gültigen 64-ms-Fenstern. Sie ist kein Anteil richtig erkannter Aktionen. Für Ereignisse gelten die bisherigen Mindesthaltezeiten. Pro Ereignis zählt höchstens ein Treffer mit zwei Fenstern Toleranz. Schwellen wurden anhand der Validierung für F0,5 gewählt. Fehlalarme zählen einzelne Gestenerkennungen vor der Windows-Steuerung.',
            '','## Wie stark sinkt die Erkennung bei strengeren Schwellen?','',
            '| Modell | Vorgabe pro Stunde | Validierung pro Stunde | Test pro Stunde | Erkannte Ereignisse im Test | Stummgeschaltete Klassen |',
            '|---|---:|---:|---:|---:|---:|']
    for model in [ref,best]:
        for b,r in limits[model].items():
            lines.append(f'| {model} | {b} | {number(dev[model][b]["false_activations_per_hour"])} | {number(r["false_activations_per_hour"])} | {pct(r["recall"])} | {len(r["muted_classes"])} |')
    lines+=['','Das Budget wird gleich auf die Klassen verteilt. Die im Test tatsächlich beobachteten Werte können abweichen. Eine Klasse ohne zulässige Schwelle bleibt stumm.',
            '','## Datenbasis und Grenzen','',
            '| Aufteilung | Personen | Aufnahmen | Gültige Fenster | Verwendete Fenster | Gültige Stunden |',
            '|---|---:|---:|---:|---:|---:|']
    for k,r in split.items():
        lines.append(f'| {k} | {r["people"]} | {number(r["recordings"],0)} | {number(r["frames"],0)} | {number(r["used"],0)} | {number(r["hours"])} |')
    b=personal['models'][best];base=personal['models'][ref]
    q=probe['historical_test'];cv=probe['cross_validation']
    lines+=['',
        'Die Personen sind zwischen den drei Gruppen getrennt. Das historische Testmaterial wurde bereits in früheren Untersuchungen verwendet. Der alte Pilot mit 40 Aufnahmen ist ein zusätzlicher Vergleich und kein weiterer unabhängiger Test.',
        '',
        'Die Forschungsdaten kommen aus dem verfügbaren Teil von emg2pose. Acht von 16 Elektroden wurden benutzt und die fehlenden für den Pose-Schätzer interpoliert. Die Zielmarken stammen aus Bewegungsregeln und teils aus Übungsabschnitten. Das Modell erhält geschätzte Gelenkwinkel und EMG-Merkmale bis zum jeweiligen Zeitpunkt. Die vorgelagerte Auswahl gültiger Fenster basiert auf verfügbarer Bewegungsverfolgung. Im Training wurden seltene Bewegungen stärker berücksichtigt. Die Testdaten enthalten alle verfügbaren gültigen Fenster einschließlich der Pausen.',
        '',
        '## Wiedergabe persönlicher Bandaufnahmen','',
        f'In {personal["rounds"]} früheren Runden mit {personal["cues"]} Signalen lagen Ruhe, Faust und Öffnen vor. Die Auswertung zählt die Zeit von 250 bis 1.100 ms nach jeder Aufforderung. Bei {b["cues_with_other_onsets"]} von {personal["cues"]} Signalen begann mit Modell L mindestens eine weitere erkannte Geste, abgesehen von natürlichen Schließ- und Öffnungsbewegungen.',
        '',
        '| Modell auf denselben zwei persönlichen Runden | Faust AP | Öffnen AP |',
        '|---|---:|---:|',
        f'| Referenz {ref} | {pct(base["cue_core_AP"]["grip"])} | {pct(base["cue_core_AP"]["spread"])} |',
        f'| {best} ohne persönliche Kalibrierung | {pct(b["cue_core_AP"]["grip"])} | {pct(b["cue_core_AP"]["spread"])} |',
        f'| {best} mit persönlichem Zusatzmodell für zwei Haltungen und Ruhe | {pct(q["AP"]["fist"])} | {pct(q["AP"]["open"])} |',
        '',
        f'Für das [separate persönliche Modell](personal_result.json) wurden vier andere Runden mit {cv["cues"]} Aufforderungen verwendet. Wenn jeweils eine dieser vier Runden zur Prüfung ausgelassen wurde, betrug die mittlere AP für die beiden Haltungen {pct(cv["macro_AP_two_postures"])}. Auf den beiden bereits bekannten historischen Runden lag sie bei {pct(q["macro_AP_two_postures"])}. Dort stimmte die Zuordnung zu den drei Zuständen in {pct(q["accuracy"])} der {q["scored_frames"]} bewerteten Fenster mit der Aufforderung überein.',
        '',
        'Dieser Zusatzversuch folgte auf den beobachteten Rückgang bei der Faust. Das Zusatzmodell kennt nur die beiden Haltungen und Ruhe. Die Übungssignale geben keine unabhängig geprüften Bewegungsgrenzen vor. Es fehlt ein Alltagstest mit allen 13 Gesten am echten Band.',
        '',
        '## Ausführung und Nachweise','',
        f'Das Paket [Nelloz-004.pt](Nelloz-004.pt) enthält den ausgewählten Gestenkopf und die Schwellen. Der vorhandene eingefrorene Pose-Schätzer wird separat benötigt. Bei {number(stream["validation_rows"],0)} einzeln verarbeiteten Fenstern lag der größte Unterschied zur Stapelverarbeitung bei {stream["absolute_max_error"]:.3g}. Die Laufzeit betrug im Median {number(stream["one_thread_ms"]["p50"],3)} ms, das 95. Perzentil {number(stream["one_thread_ms"]["p95"],3)} ms. Gemessen wurden Merkmalsaufbereitung und Klassifikation ab gespeicherten Spektren. Funk, Filtern, Pose-Schätzung, Sammeln der Messfenster, Halten und Systemeingabe kommen hinzu.',
        '',
        'Die installierte Steuerung blieb unverändert. [Maschinenlesbarer Bericht](report.json) · [Testwerte](test_results.json) · [Betriebspunkte](test_budgets.json) · [Kontrollprüfungen](checks.json) · [Bandwiedergabe](band_replay.json) · [Vergleich mit Aufgabe 003](historical_pilot.json) · [Versuchsaufbau](protocol.json) · [Zusatzvergleich](extension.json)']
    (OUT/'Ergebnisse.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(lines[2],lines[4])
if __name__=='__main__':main()
