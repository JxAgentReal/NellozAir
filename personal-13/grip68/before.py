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

    @staticmethod
    def signal_success(message,hz):
        print(message,flush=True)
        def tone():
            try:
                import winsound
                winsound.Beep(hz,85)
            except (ImportError,RuntimeError,OSError):pass
        threading.Thread(target=tone,daemon=True).start()

    def clipboard_action(self,label,stamp,desktop):
        if label=='grip' and not self.pending and not self.copied and stamp>=self.next_copy:
            self.next_copy=stamp+.45
            ticket=desktop.copy_selected()
            if ticket:
                self.copied=None
                self.pending=(ticket,stamp+.65)
            else:print("Faust erkannt, keine bestätigte Auswahl.",flush=True)
        elif label=='spread' and self.copied and stamp>=self.next_paste:
            seq,until=self.copied
            self.next_paste=stamp+.45
            if stamp>until:self.copied=None
            elif desktop.paste_clipboard(seq):
                self.copied=None
                self.signal_success("Einfügebefehl gesendet.",1100)
            else:print("Hand offen, Ziel oder Zwischenablage nicht bestätigt.",flush=True)

    def contextual(self,stamp,pose,confidence,desktop,commands):
        if self.peace_held:
            self.peace_release=0 if pose=='peace' else self.peace_release+1
            if self.peace_release>=3:self.peace_held=False
            elif pose=='peace':return
        if pose not in ('grip','spread','peace'):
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
            if (stamp>=self.cut_after and not commands.contacts and not commands.taps
                    and not commands.count and not self.pending and len(window)>=4
                    and duration>=.33 and mean>=self.PEACE_MEAN and min(scores)>=.30
                    and sum(q>=self.PEACE_MEAN for q in scores)>=2):
                sent=desktop.cut_confirmed_text(target)
                self.cut_after=stamp+3
                self.peace_held=bool(sent)
                self.peace_release=0
                self.trail.clear()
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
                self.open_armed=True
                self.pose_frames=0
                self.trail.clear()
                self.previous_candidate=None
                self.next_paste=stamp+.25
                self.signal_success("Auswahl kopiert.",740)
            elif stamp>until:print("Kopieren nicht bestätigt.",flush=True)
            if seq or stamp>until:self.pending=None
        result=self.feed(event,stamp)
        feature=self.extractor.feed(event) if self.extractor else None
        busy=contacts.pressed_at is not None or contacts.middle_pressed or contacts.scroll_started is not None
        if self.diag_until is None:self.diag_until=stamp+180
        if stamp<self.diag_until and result and stamp>=self.diag_next:
            self.diag_next=stamp+.23
            print(time.strftime("%H:%M:%S"),"EMG",*result,"Faustprofil",self.last_pose,
                  "Kontakt",bool(busy or stamp-contacts.last_edge<.25),
                  "Auswahl",bool(desktop.edit_target(selection=True)),"Kopie",bool(self.copied),flush=True)
        if busy or stamp-self.grip_until>0:
            commands.knob=False
            commands.dial=None
        if busy or stamp-contacts.last_edge<.25:
            self.trail.clear()
            self.specialist_votes.clear()
            self.pose_frames=0
            self.previous_candidate=None
            self.grip_evidence=-1
            self.blocked=stamp+.25
            self.confirm=None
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
            if stamp>self.blocked:self.selected_fist(stamp,desktop)
            if pose!='open':self.open_armed=True
            if (pose=='fist' and self.pose_frames>=3 and stamp<=self.grip_evidence
                    and not self.copied and not self.pending and desktop.edit_target(selection=True)):
                self.clipboard_action('grip',stamp,desktop)
            if (pose=='open' and self.open_armed and self.pose_frames>=3 and self.copied
                    and stamp>=self.next_paste and desktop.focus()):
                self.clipboard_action('spread',stamp,desktop)
                self.open_armed=bool(self.copied)
        if not result:return
        label,pose,confidence=result
        self.contextual(stamp,pose,confidence,desktop,commands)
        if label=='peace':label='-'
        if pose=='grip' and confidence>=.33:
            self.grip_evidence=stamp+.40
            if (self.last_pose=='fist' and self.pose_frames>=3 and not self.copied
                    and not self.pending and desktop.edit_target(selection=True)):
                self.clipboard_action('grip',stamp,desktop)
        partner={'grip':'fist','spread':'open'}.get(pose)
        corroborated=partner and self.last_pose==partner and self.pose_frames>=3
        previous=self.previous_candidate
        self.previous_candidate=None
        if partner and confidence>=(.60 if corroborated else .70):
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
        self.clipboard_action(label,stamp,desktop)
        if label=='grip':self.grip_until=stamp+1.6
        commands.feed(set(),stamp)
        commands.feed({label},stamp,palm_up=contacts.roll_up,held_fingers=commands.contacts,confirmed=True)

    def worker(self):
        root=Path(__file__).resolve().parents[2]/'personal-13'
        try:
            with subprocess.Popen([str(root/'.venv/Scripts/python.exe'),'-B','-u',str(root/'frozen67/worker.py')],
                    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,
                    creationflags=subprocess.CREATE_NO_WINDOW) as p:
                self.child=p
                if p.stdout.readline().strip()!=b'ready':raise RuntimeError('Modellstart fehlgeschlagen')
                print('Nelloz 67 bereit. Modell f6524985.',flush=True)
                while not self.closed:
                    job=self.jobs.get()
                    if job is None:break
                    serial,stamp,raw=job
                    if time.monotonic()-stamp>.16:continue
                    p.stdin.write(struct.pack('<Qd',serial,stamp)+raw)
                    p.stdin.flush()
                    label,pose,confidence=p.stdout.readline().decode().split()
                    self.out.put((serial,stamp,label,pose,float(confidence)))
        except Exception as exc:
            if not self.closed:print('Persönliche Gesten pausiert:',exc,flush=True)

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
        if len(self.frames)==192 and self.counter%16==0:
            self.serial+=1
            if not self.jobs.full():
                self.jobs.put_nowait((self.serial,stamp,b''.join(self.frames)))
        while not self.out.empty():
            serial,when,label,pose,confidence=self.out.get()
            if self.diag_until and stamp<self.diag_until and stamp>=self.diag_next and (when<=self.blocked or stamp-when>.18):
                self.diag_next=stamp+.23
                print(time.strftime("%H:%M:%S"),"EMG",pose,confidence,"gesperrt",when<=self.blocked,"Alter_ms",round(1000*(stamp-when)),flush=True)
            if serial>=self.minimum and 0<=stamp-when<=.18 and when>self.blocked:
                return label,pose,confidence

    def close(self):
        self.closed=True
        if self.child and self.child.poll() is None:self.child.terminate()
        try:self.jobs.put_nowait(None)
        except queue.Full:pass
        self.thread.join(.6)
