"""Offline heads, distinct input formats. Call on the matching feature extractor output only."""
from pathlib import Path
import joblib,numpy as np
class PublicModel:
    def __init__(self,root=Path(__file__).resolve().parent):
        self.root=Path(root);self.loaded={}
    def predict(self,head,features):
        if head=='pose':
            from pose import Head,torch,classes
            if 'pose' not in self.loaded:
                m=Head()
                m.load_state_dict(torch.load(self.root/'pose193.pt',map_location='cpu',weights_only=True)['state'])
                self.loaded['pose']=m.eval()
            with torch.no_grad():
                return classes,self.loaded['pose'](torch.as_tensor(features,dtype=torch.float32)).sigmoid().numpy()
        if head not in ['epn_peak','ozdemir','grab','meta','put','background']:raise ValueError(head)
        if head not in self.loaded:self.loaded[head]=joblib.load(self.root/(head+'.joblib'))
        obj=self.loaded[head]
        if head=='background':return ['background','motion'],obj.predict_proba(features)
        if 'scaler' in obj:features=obj['scaler'].transform(features)
        return obj['classes'],obj['model'].predict_proba(features)
