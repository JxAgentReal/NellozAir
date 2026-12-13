"""Keep EMG classification outside the Windows input loop."""
from collections import deque
from pathlib import Path
import os,queue,struct,subprocess,threading,time


class Personal:
    PEACE_MEAN=.40
    def __init__(self,profile=None):
        self.profile=profile if hasattr(profile,'extractor') else None
        self.extractor=self.profile.extractor() if self.profile else None
        self.jobs=queue.Queue(1)
        self.out=queue.SimpleQueue()
        self.frames=deque(maxlen=192)
        self.serial=0
        self.modern=False
        self.focus260=False
        self.diag_until=None
        self.diag_next=0
        self.clear()
        self.signal=self
        self.closed=False
        self.child=None
        self.thread=threading.Thread(target=self.worker,daemon=True)
        self.thread.start()

    def clear(self,keep_copy=False):
        if self.extractor:self.extractor.clear()
        self.last_pose=None
        self.previous_candidate=None
        self.trail=deque(maxlen=6)
        self.specialist_votes=deque(maxlen=9)
        self.clip_votes=deque(maxlen=5)
        self.clip_notice=0
        self.clip_consumed=False
        self.grip_guard=0
        self.aux=None
        self.recent=deque(maxlen=7)
        self.intent=deque(maxlen=7)
        self.specialist_block=-1
        self.last_prediction=-1
        self.grip_evidence=-1
        self.open_armed=True
        self.pose_frames=0
        self.next_copy=self.next_paste=0
        self.frames.clear()
        self.sequence=None
        self.serial+=2
        self.minimum=self.serial
        self.blocked=0
        self.counter=0
        if not keep_copy:
            self.pending=self.copied=None
            self.cut_after=0
            self.peace_held=False
            self.peace_release=0
        self.grip_until=0
        self.confirm=None
        self.permit=None
        self.continuation=None
        self.suspended=False

    @staticmethod
    def signal_success(message,hz):
        print(message,flush=True)
        def tone():
            try:
                import winsound
                winsound.Beep(hz,85)
            except (ImportError,RuntimeError,OSError):pass
        threading.Thread(target=tone,daemon=True).start()

    def clipboard_action(self,label,stamp,desktop,expected=None):
        if label=='grip' and not self.pending and not self.copied and stamp>=self.next_copy:
            self.next_copy=stamp+.45
            ticket=desktop.copy_selected(expected=expected) if expected is not None else desktop.copy_selected()
            if ticket:
                self.copied=None
                self.pending=(ticket,stamp+.65)
            else:print("Faust erkannt, keine bestätigte Auswahl.",flush=True)
        elif label=='spread' and self.copied and stamp>=self.next_paste:
            seq,until=self.copied
            self.next_paste=stamp+.45
            if stamp>until:self.copied=None
            elif (desktop.paste_clipboard(seq,expected=expected) if expected is not None else desktop.paste_clipboard(seq)):
                self.copied=None
                self.signal_success("Einfügebefehl gesendet.",1100)
            else:print("Hand offen, Ziel oder Zwischenablage nicht bestätigt.",flush=True)

    def contextual(self,stamp,pose,confidence,desktop,commands):
        if self.peace_held:
            self.peace_release=0 if pose=='peace' else self.peace_release+1
            if self.peace_release>=3:self.peace_held=False
            elif pose=='peace':return
        if pose not in ('grip','spread','peace') or (self.aux is not None and pose!='peace'):
            self.trail.clear()
            return
        target=desktop.focus() if pose=='spread' else desktop.edit_target(selection=True)
        if not target or (pose=='spread' and not self.copied):
            self.trail.clear()
            return
        if self.trail:
            prior=self.trail[-1]
            if prior[1:3]!=(pose,target) or stamp-prior[0]>.30:self.trail.clear()
        self.trail.append((stamp,pose,target,confidence,self.last_pose))
        window=list(self.trail)[-4:] if pose=='peace' else list(self.trail)
        duration=stamp-window[0][0]
        scores=[p[3] for p in window]
        mean=sum(scores)/len(scores)
        if pose=='peace':
            if (self.permitted('peace',target,stamp) and stamp>=self.cut_after and not commands.contacts and not commands.taps
                    and not commands.count and not self.pending and len(window)>=4
                    and duration>=.33 and mean>=self.PEACE_MEAN and min(scores)>=.30
                    and sum(q>=self.PEACE_MEAN for q in scores)>=2):
                sent=desktop.cut_confirmed_text(target)
                self.cut_after=stamp+3
                self.peace_held=bool(sent)
                self.peace_release=0
                self.trail.clear()
                self.permit=None
                if sent:
                    self.copied=None
                    self.signal_success("Handgeste cut gesendet",900)
                else:print("Peace blockiert, keine editierbare Textauswahl bestätigt.",flush=True)
            return
        specialist='fist' if pose=='grip' else 'open'
        votes=sum(p[4]==specialist for p in window)
        if len(window)>=3 and duration>=.21 and ((mean>=.28 and votes>=2) or (mean>=.44 and len(window)>=4)):
            self.clipboard_action(pose,stamp,desktop)

    def selected_fist(self,stamp,desktop):
        # Demand a sustained specialist signal on one selected control.
        # A low-confidence everyday prediction alone must not veto a fist.
        votes=self.specialist_votes
        if self.pending or self.copied or stamp<self.specialist_block or stamp-self.last_prediction>.30:
            votes.clear()
            return
        target=desktop.edit_target(selection=True)
        if not target or (votes and (target!=votes[-1][1] or stamp-votes[-1][0]>.15)):
            votes.clear()
        if not target:return
        votes.append((stamp,target,self.last_pose=='fist'))
        if (self.last_pose=='fist' and stamp-votes[0][0]>=.35 and
                sum(v[2] for v in votes)>=6):
            votes.clear()
            self.clipboard_action('grip',stamp,desktop)

    def paired(self,stamp,desktop,commands,pose,confidence):
        opening=bool(self.copied)
        target=desktop.focus() if opening else desktop.edit_target(selection=True)
        if (not target or self.pending or (opening and stamp<self.next_paste)
                or commands.contacts or commands.taps or commands.count
                or (pose in ('peace','middle-snap','wiggle') and confidence>=.40)):
            self.intent.clear()
            return
        if self.intent:
            last=self.intent[-1]
            if (opening,target)!=last[:2] or stamp-last[2]>.26:self.intent.clear()
        j=int(opening)
        calibrated,short,raw=self.aux[j::2]
        votes=sum(p==('open' if opening else 'fist') for p in self.recent)
        score=(.75*short+.10*calibrated+.15*votes/7 if opening else
               .20*raw+.40*short+.25*calibrated+.15*votes/7)
        self.intent.append((opening,target,stamp,score,raw))
        window=list(self.intent)
        def held(n,minimum):
            return (len(window)>=n and stamp-window[-n][2]>=.09*(n-1)
                    and sum(row[3] for row in window[-n:])>=minimum*n)
        def stable(n,minimum):
            scores=[row[3] for row in window[-n:]]
            return (len(scores)==n and stamp-window[-n][2]>=.09*(n-1)
                    and .60*sum(scores)/n+.40*min(scores)>=minimum)
        ready=(held(4,.30) or held(3,.45)) if opening else (
            stable(7,.51) or stable(4,.65))
        # A sustained high-confidence long-window pose may outlast its onset.
        strong=(len(window)>=3 and stamp-window[-3][2]>=.18 and
                min(row[4] for row in window[-3:])>=.65 and
                sum(row[4] for row in window[-3:])>=2.10)
        action='spread' if opening else 'grip'
        if (ready or strong) and self.permitted(action,target,stamp):
            if not self.focus260 or self.clip_consumed!=action:
                self.clipboard_action(action,stamp,desktop,target if self.focus260 else None)
                if self.focus260:self.clip_consumed=action
            self.permit=None
            self.intent.clear()

    def permitted(self,action,target,stamp):
        if not self.modern:return True
        p=self.permit
        return bool(p and p[:2]==(action,target) and stamp<=p[2])

    def held_clipboard(self,stamp,pose,q,desktop,commands):
        # A long, clear pose and a matching hand profile may confirm
        # a missed onset. Never probe for a selection by sending a shortcut.
        votes=self.clip_votes
        if pose not in ('grip','spread'):
            self.clip_consumed=False
            votes.clear()
            return
        opening=pose=='spread'
        if pose=='grip' and q>=.45:self.grip_guard=stamp+.90
        if (self.pending or opening!=bool(self.copied) or self.aux is None
                or commands.contacts or commands.taps or commands.count
                or q<.80 or stamp<(self.next_paste if opening else self.next_copy)):
            votes.clear()
            return
        target=desktop.focus() if opening else desktop.edit_target(selection=True)
        if not target:
            votes.clear()
            if q>=.90 and stamp>=self.clip_notice:
                print("Öffnen erkannt, kein freies Textfeld." if opening else
                      "Faust erkannt, Windows meldet keine Auswahl.",flush=True)
                self.clip_notice=stamp+1.5
            return
        if votes and (votes[-1][:2]!=(pose,target) or not 0<stamp-votes[-1][2]<=.28):
            votes.clear()
        if self.clip_consumed==pose:return
        aux=self.aux[int(opening)::2]
        support=max(aux)>=.30 or self.last_pose==('open' if opening else 'fist')
        votes.append((pose,target,stamp,q,support))
        if (len(votes)<3 or stamp-votes[0][2]<.21 or sum(row[3] for row in votes)<.90*len(votes)
                or sum(row[4] for row in votes)<2):
            return
        self.clipboard_action(pose,stamp,desktop,target)
        self.clip_consumed=pose
        self.permit=None
        self.intent.clear()
        votes.clear()

    def confirmed_route(self,result,stamp,commands,contacts,desktop):
        # A specialist may corroborate a proposal, never create one on its own.
        label,pose,confidence=result
        if commands.count and stamp-commands.count[1]>1.3:commands.count=None
        if pose!='grip':
            commands.knob=False
            commands.dial=None
        if self.focus260:
            self.held_clipboard(stamp,pose,confidence,desktop,commands)
            if pose=='peace' and (self.pending or self.copied or stamp<self.grip_guard):
                self.trail.clear()
                self.permit=None
                return
        if pose=='everyday' or commands.contacts:
            self.permit=self.continuation=None
            self.intent.clear()
            self.trail.clear()
            self.recent.clear()
            if pose=='everyday' and self.peace_held:
                self.peace_release+=1
                if self.peace_release>=3:self.peace_held=False
            return
        if self.permit and (pose!=self.permit[0] or stamp>self.permit[2]):self.permit=None
        if label in ('peace','grip','spread') and pose==label and not commands.taps and not commands.count:
            target=desktop.focus() if label=='spread' else desktop.edit_target(selection=True)
            if target:self.permit=(label,target,stamp+.50)
        self.contextual(stamp,pose,confidence,desktop,commands)
        if self.aux is not None and pose==('spread' if self.copied else 'grip'):
            self.paired(stamp,desktop,commands,pose,confidence)
        else:self.intent.clear()
        # A cut must always go through contextual() with a stable text selection.
        if label=='peace':return
        # A confirmed prefix can be followed faster than the global cooldown.
        next_part=(commands.taps and commands.taps[-1][0]=='little' and pose=='ring-tap') or (
            commands.count and (commands.count[0],pose) in (('one','two'),('two','three')))
        if label=='-' and next_part and confidence>=.70:
            last=self.continuation
            self.continuation=(pose,stamp)
            if last and last[0]==pose and .06<=stamp-last[1]<=.19:label=pose
        else:self.continuation=None
        if label=='-':return
        self.continuation=None
        if label=='grip':self.grip_until=stamp+1.6
        commands.feed(set(),stamp)
        commands.feed({label},stamp,palm_up=contacts.roll_up,held_fingers=commands.contacts,confirmed=True)

    def route(self,event,stamp,commands,contacts,desktop):
        if self.copied and stamp>self.copied[1]:self.copied=None
        if self.copied and self.counter%16==0 and desktop.clipboard_changed(self.copied[0]) is True:
            self.copied=None
            print("Neue Zwischenablage, alte Kopie freigegeben.",flush=True)
        if self.pending:
            ticket,until=self.pending
            seq=desktop.copy_result(ticket)
            if seq and stamp<=until:
                self.copied=(seq,stamp+25)
                self.intent.clear()
                self.recent.clear()
                self.open_armed=True
                self.pose_frames=0
                self.trail.clear()
                self.previous_candidate=None
                self.next_paste=stamp+.25
                self.signal_success("Auswahl kopiert.",740)
            elif stamp>until:print("Kopieren nicht bestätigt.",flush=True)
            if seq or stamp>until:self.pending=None
        busy=contacts.pressed_at is not None or contacts.middle_pressed or contacts.scroll_started is not None
        if self.modern:
            suspended=busy or stamp-contacts.last_edge<.25 or stamp<=self.blocked or bool(commands.contacts)
            if suspended and not self.suspended:
                self.serial+=2
                self.minimum=self.serial
                self.clip_votes.clear()
                self.permit=self.continuation=None
                self.intent.clear()
                self.trail.clear()
                self.recent.clear()
                commands.knob=False
                commands.dial=None
            self.suspended=suspended
        result=self.feed(event,stamp)
        feature=self.extractor.feed(event) if self.extractor else None
        if self.diag_until is None:self.diag_until=stamp+180
        if stamp<self.diag_until and result and stamp>=self.diag_next:
            self.diag_next=stamp+.23
            print(time.strftime("%H:%M:%S"),"EMG",*result,"Faustprofil",self.last_pose,
                  "Kontakt",bool(busy or stamp-contacts.last_edge<.25),
                  "Auswahl",bool(desktop.edit_target(selection=True)),"Kopie",bool(self.copied),
                  "Fusion",tuple(round(x,3) for x in self.aux) if self.aux is not None else None,flush=True)
        if busy or stamp-self.grip_until>0:
            commands.knob=False
            commands.dial=None
        if busy or stamp-contacts.last_edge<.25:
            self.trail.clear()
            self.intent.clear()
            self.recent.clear()
            self.specialist_votes.clear()
            self.pose_frames=0
            self.previous_candidate=None
            self.grip_evidence=-1
            self.blocked=max(self.blocked,stamp+.25)
            self.confirm=None
            return
        if self.modern:
            if self.suspended:return
            if feature is not None:
                self.last_pose=self.profile.classify(feature)
                self.recent.append(self.last_pose)
            if result:self.confirmed_route(result,stamp,commands,contacts,desktop)
            return
        if result:
            self.last_prediction=stamp
            _,candidate,score=result
            if candidate in ('peace','wiggle','middle-snap','spread') or (
                    candidate not in ('everyday','grip') and score>=.40):
                self.specialist_block=stamp+.40
                self.specialist_votes.clear()
                self.grip_evidence=-1
        if feature is not None:
            pose=self.profile.classify(feature)
            self.pose_frames=self.pose_frames+1 if pose==self.last_pose else 1
            self.last_pose=pose
            self.recent.append(pose)
            if self.aux is None and stamp>self.blocked:self.selected_fist(stamp,desktop)
            if pose!='open':self.open_armed=True
            if (self.aux is None and pose=='fist' and self.pose_frames>=3 and stamp<=self.grip_evidence
                    and not self.copied and not self.pending and desktop.edit_target(selection=True)):
                self.clipboard_action('grip',stamp,desktop)
            if (self.aux is None and pose=='open' and self.open_armed and self.pose_frames>=3 and self.copied
                    and stamp>=self.next_paste and desktop.focus()):
                self.clipboard_action('spread',stamp,desktop)
                self.open_armed=bool(self.copied)
        if not result:return
        label,pose,confidence=result
        self.contextual(stamp,pose,confidence,desktop,commands)
        if label=='peace':label='-'
        if self.aux is not None:
            self.paired(stamp,desktop,commands,pose,confidence)
        elif pose=='grip' and confidence>=.33:
            self.grip_evidence=stamp+.40
            if (self.last_pose=='fist' and self.pose_frames>=3 and not self.copied
                    and not self.pending and desktop.edit_target(selection=True)):
                self.clipboard_action('grip',stamp,desktop)
        partner={'grip':'fist','spread':'open'}.get(pose)
        corroborated=partner and self.last_pose==partner and self.pose_frames>=3
        previous=self.previous_candidate
        self.previous_candidate=None
        if self.aux is None and partner and confidence>=(.60 if corroborated else .70):
            self.previous_candidate=(pose,stamp)
            if previous and previous[0]==pose and stamp-previous[1]<=.28:
                if (pose=='spread' and self.copied) or (pose=='grip' and desktop.edit_target(selection=True)):
                    self.clipboard_action(pose,stamp,desktop)
        if pose!='grip':
            commands.knob=False
            commands.dial=None
        if self.confirm:
            candidate,until=self.confirm
            self.confirm=None
            if pose==candidate and confidence>=.65 and stamp<=until:label=candidate
        elif label in ('point','middle-snap','wiggle'):
            self.confirm=(label,stamp+.25)
            return
        if label=='-' and confidence>=.70:
            if commands.taps and pose=='ring-tap':label=pose
            if commands.count and (commands.count[0],pose) in [('one','two'),('two','three')]:label=pose
        if label=='-':return
        if self.aux is None:self.clipboard_action(label,stamp,desktop)
        if label=='grip':self.grip_until=stamp+1.6
        commands.feed(set(),stamp)
        commands.feed({label},stamp,palm_up=contacts.roll_up,held_fingers=commands.contacts,confirmed=True)

    def worker(self):
        root=Path(__file__).resolve().parents[2]/'personal-13'
        for model in ('focus260','command230'):
            if self.closed:return
            if not (root/model/'enabled.flag').is_file():continue
            self.modern=True
            self.focus260=model=='focus260'
            try:
                self.serve(root,model)
                return
            except Exception as exc:
                if self.closed:return
                print('Nelloz',model,'ausgefallen, versuche Ersatzmodell.',exc,flush=True)
                self.minimum=self.serial+1
        self.focus260=self.modern=self.suspended=False
        try:
            self.serve(root,'grip68')
        except Exception as exc:
            if not self.closed:print('Persönliche Gesten pausiert:',exc,flush=True)

    def serve(self,root,model):
        script='worker260.py' if model=='focus260' else 'live.py'
        with subprocess.Popen([str(root/'.venv/Scripts/python.exe'),'-B','-u',str(root/model/script)],
                env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,
                creationflags=subprocess.CREATE_NO_WINDOW) as p:
            self.child=p
            if p.stdout.readline().strip()!=b'ready':raise RuntimeError('Modellstart fehlgeschlagen')
            print('Nelloz 260 bereit. Persönliche Gesten und selektive Bestätigung aktiv.' if model=='focus260' else
                  'Nelloz 230 bereit. Ruhefilter und Befehlsbestätigung aktiv.' if self.modern else
                  'Nelloz 67 bereit. Modell f6524985 mit Griff-Fusion 68.',flush=True)
            while not self.closed:
                job=self.jobs.get()
                if job is None:break
                serial,stamp,raw=job
                if time.monotonic()-stamp>.16:continue
                p.stdin.write(struct.pack('<Qd',serial,stamp)+raw)
                p.stdin.flush()
                label,pose,confidence,*extra=p.stdout.readline().decode().split()
                if len(extra)!=6:raise RuntimeError('Unvollständige Modellantwort')
                self.out.put((serial,stamp,label,pose,float(confidence),tuple(map(float,extra))))

    def feed(self,event,stamp):
        seq=event['sequence']
        if self.sequence is not None and seq!=self.sequence+1:self.clear(keep_copy=True)
        self.sequence=seq
        values=event['values']
        if len(values)!=128:
            self.clear()
            return
        self.frames.append(struct.pack('<128H',*values))
        self.counter+=1
        if len(self.frames)==192 and self.counter%16==0 and not self.suspended:
            self.serial+=1
            if not self.jobs.full():
                self.jobs.put_nowait((self.serial,stamp,b''.join(self.frames)))
        while not self.out.empty():
            serial,when,label,pose,confidence,*extra=self.out.get()
            if self.diag_until and stamp<self.diag_until and stamp>=self.diag_next and (when<=self.blocked or stamp-when>.18):
                self.diag_next=stamp+.23
                print(time.strftime("%H:%M:%S"),"EMG",pose,confidence,"gesperrt",when<=self.blocked,"Alter_ms",round(1000*(stamp-when)),flush=True)
            if serial>=self.minimum and 0<=stamp-when<=.18 and when>self.blocked:
                self.aux=extra[0] if extra else None
                return label,pose,confidence

    def close(self):
        self.closed=True
        if self.child and self.child.poll() is None:self.child.terminate()
        try:self.jobs.put_nowait(None)
        except queue.Full:pass
        self.thread.join(.6)
