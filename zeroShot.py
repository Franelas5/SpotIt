import cv2
import numpy as np


DESCRIPTIONS = {
    '50yardline': '50 yard line marking on a football field',
    'nflshield': 'NFL shield emblem', 'penaltyflag': 'football penalty flag',
    'goalpost': 'American football goal post', 'yardagemarker': 'football yardage marker',
    'playboard': 'football strategy play diagram on a board', 'touchdown': 'football touchdown signal',
    'sack': 'football defender sacking the quarterback', 'hike': 'center snapping a football',
    'americanflag': 'United States flag', 'watercooler': 'water cooler',
    'snackvendor': 'stadium snack vendor', 'nfclogo': 'National Football Conference logo',
    'sanfrancisco49erslogo': 'San Francisco 49ers team logo',
    'sanfrancisco49erswordmark': 'San Francisco 49ers lettering wordmark',
    'homejersey': 'red San Francisco 49ers home football jersey',
    'roadjersey': 'white San Francisco 49ers away football jersey',
    'foreverfaithful': 'Forever Faithful slogan', 'number1fan': 'number one fan',
    'foamfinger': 'foam fan finger', 'mouthguard': 'sports mouth guard',
    'shoulderpads': 'American football shoulder pads', 'waterbottle': 'water bottle',
    'runningback': 'American football running back', 'quarterback': 'American football quarterback',
    'kicker': 'football player kicking a ball', 'tackle': 'football player tackling another player',
    'huddle': 'football team huddle', 'thecitybythebay': 'San Francisco city by the bay skyline',
    'stateflag': 'California state flag with bear', 'goldengatebridge': 'Golden Gate Bridge',
    'lombardstreet': 'winding Lombard Street in San Francisco', 'rowhome': 'San Francisco row house',
    'palmtrees': 'palm trees', 'californiaroll': 'California sushi roll', 'football': 'American football ball',
    'helmet': 'American football helmet', 'wharf': 'Fishermans Wharf', 'trolley': 'San Francisco cable car trolley',
    'lightbulb': 'light bulb', 'spiderweb': 'spider web', 'babybottle': 'baby bottle',
    'trebleclef': 'treble clef', 'exclamationpoint': 'exclamation mark', 'fourleafclover': 'four leaf clover',
    'greensplats': 'green paint splatter', 'icecube': 'ice cube', 'stopsign': 'stop or no entry traffic sign',
    'questionmark': 'question mark', 'compassrose': 'compass rose', 'gingerbreadman': 'gingerbread man',
    'knight': 'chess knight piece', 'water': 'water droplet', 'hikingboots': 'hiking boots',
    'mountainlion': 'mountain lion', 'snowyegret': 'snowy egret', 'bearprint': 'bear paw print',
    'coyoteprint': 'coyote paw print', 'prairiedog': 'prairie dog', 'grizzlybear': 'grizzly bear',
    'oakleafandacorn': 'oak leaf and acorn', 'treefrog': 'tree frog', 'joshuatreeleafandflower': 'Joshua tree leaf and flower',
    'grayfox': 'gray fox', 'pitcherplant': 'pitcher plant', 'sequoialeafandcone': 'sequoia leaf and cone',
    'deerprint': 'deer hoof print', 'rabbitprint': 'rabbit paw print', 'hornedlizard': 'horned lizard',
    'bighornsheep': 'bighorn sheep', 'kangaroorat': 'kangaroo rat', 'aspenleafandflower': 'aspen leaf and flower',
    'sleepingbag': 'sleeping bag', 'red-tailedhawk': 'red-tailed hawk',
    'sycamoreleafandflower': 'sycamore leaf and flower', 'plumerialeafandflower': 'plumeria leaf and flower',
    'birdprint': 'bird footprint', 'forget-me-nots': 'forget-me-not flowers', 'pricklypear': 'prickly pear cactus',
    'monkeyflower': 'monkey flower', 'campfire': 'camp fire', 'firefly': 'firefly',
}


def unitRows(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def cardMasks(image):

    h, w = image.shape[:2]
    size = min(h, w)
    gray = np.mean(image, axis=2).astype(np.uint8)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    candidates=[]
    for percentile in (75, 82, 90):
        cutoff=max(65,np.percentile(smooth,percentile))
        paper=((smooth>=cutoff)&(hsv[:,:,1]<100)).astype(np.uint8)*255
        paper=cv2.morphologyEx(paper,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
        contours,unused=cv2.findContours(paper,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area=cv2.contourArea(c)
            if len(c)<5 or not .009*h*w<area<.55*h*w: continue
            oval=cv2.fitEllipse(c)
            (x,y),(a,b),angle=oval
            if min(a,b)<.12*size or min(a,b)/max(a,b)<.55: continue
            if not .65<area/(np.pi*a*b/4)<1.22: continue
            candidates.append(oval)
    circles=cv2.HoughCircles(smooth,cv2.HOUGH_GRADIENT,1.2,size*.13,
                             param1=85,param2=25,minRadius=max(12,int(size*.07)),maxRadius=int(size*.43))
    if circles is not None:
        for x,y,r in circles[0]:
            candidates.append(((float(x),float(y)),(float(2*r),float(2*r)),0.))

    t=np.linspace(0,2*np.pi,100,endpoint=False)
    ranked=[]
    for oval in candidates:
        (x,y),(a,b),angle=oval
        rot=np.deg2rad(angle); dx=a/2*np.cos(t); dy=b/2*np.sin(t)
        u=dx*np.cos(rot)-dy*np.sin(rot); v=dx*np.sin(rot)+dy*np.cos(rot)
        def sample(scale):
            xx=np.clip(np.rint(x+scale*u).astype(int),0,w-1)
            yy=np.clip(np.rint(y+scale*v).astype(int),0,h-1)
            return smooth[yy,xx].astype(float),hsv[yy,xx,1]
        inside,sat=sample(.90); outside,unused=sample(1.10)
        contrast=inside-outside
        support=np.mean(contrast>12)
        white=np.mean((inside>np.percentile(smooth,65))&(sat<100))
        if support<.14 or white<.45: continue
        quality=support+.35*white+.005*np.clip(contrast,0,70).mean()
        ranked.append((quality,oval))
    ranked.sort(key=lambda item:item[0],reverse=True)
    best=-1; ovals=[]
    for i,(qa,a) in enumerate(ranked):
        for qb,b in ranked[i+1:]:
            ra=np.sqrt(np.prod(a[1]))/2; rb=np.sqrt(np.prod(b[1]))/2
            dist=np.linalg.norm(np.array(a[0])-b[0])
            if dist<.65*(ra+rb) or min(ra,rb)/max(ra,rb)<.48: continue
            score=qa+qb-.20*abs(np.log(ra/rb))
            if score>best: best=score; ovals=[a,b]
    if len(ovals)!=2:
        return []
    masks = []
    for (x,y),(a,b),angle in ovals:
        mask = np.zeros((h,w), np.uint8)
        cv2.ellipse(mask, (round(x),round(y)), (max(1,round(a*.45)),max(1,round(b*.45))), angle, 0,360,255,-1)
        masks.append(mask)

    yy,xx = np.indices((h,w))
    distances=[]
    for (x,y),(a,b),angle in ovals:
        t=np.deg2rad(angle); dx=xx-x;dy=yy-y
        distances.append(((dx*np.cos(t)+dy*np.sin(t))/(a/2))**2+((-dx*np.sin(t)+dy*np.cos(t))/(b/2))**2)
    overlap=(masks[0]>0)&(masks[1]>0)
    masks[0][overlap & (distances[0]>distances[1])]=0
    masks[1][overlap & (distances[1]>=distances[0])]=0
    return masks


def squareCrop(image, x,y,w,h,mask=None):
    pad=max(2,round(max(w,h)*.12)); side=max(w,h)+2*pad
    left=x+(w-side)//2; top=y+(h-side)//2
    out=np.full((side,side,3),255,np.uint8)
    a,b=max(0,left),max(0,top); c,d=min(image.shape[1],left+side),min(image.shape[0],top+side)
    if c>a and d>b:
        patch=image[b:d,a:c].copy()
        if mask is not None: patch[mask[b:d,a:c]==0]=255
        out[b-top:d-top,a-left:c-left]=patch
    return out


def iconRegions(image, mask):

    gray=np.mean(image,axis=2).astype(np.uint8)
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    area=np.count_nonzero(mask)
    radius=np.sqrt(area/np.pi)
    local=cv2.GaussianBlur(gray,(0,0),max(3,radius*.09)).astype(float)
    whiteLevel=np.percentile(gray[mask>0],75)
    satCutoff=max(65,np.percentile(hsv[:,:,1][mask>0],50)+30)
    fg=((hsv[:,:,1]>satCutoff) | (gray.astype(float)<local-16) | (gray.astype(float)<whiteLevel-45)) & (mask>0)
    foreground=fg.astype(np.uint8)*255
    kernel=max(3, int(radius*.04)|1)
    foreground=cv2.morphologyEx(foreground,cv2.MORPH_CLOSE,np.ones((kernel,kernel),np.uint8))
    contours,unused=cv2.findContours(foreground,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    crops=[]
    for c in sorted(contours,key=cv2.contourArea,reverse=True):
        x,y,w,h=cv2.boundingRect(c)
        if not .0012*area < w*h < .24*area or min(w,h)<5 or max(w,h)>radius*1.45:
            continue
        crops.append(squareCrop(image,x,y,w,h,mask))
        if len(crops)==12: break
    return crops


def wholeCard(image, mask):
    x,y,w,h=cv2.boundingRect(mask)
    return squareCrop(image,x,y,w,h,mask)


def hueHistogram(crop):

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    colored = (saturation >= 65) & (value >= 45)
    foreground = colored | (value < 180)

    if colored.sum() < max(20, .04 * colored.size, .25 * foreground.sum()):
        return None
    hist = np.bincount(hue[colored] // 15, minlength=12).astype(float)

    hist = hist + .5 * np.roll(hist, 1) + .5 * np.roll(hist, -1)
    return hist / hist.sum()


def colorCandidates(leftCrops, rightCrops):

    left = [hueHistogram(c) for c in leftCrops]
    right = [hueHistogram(c) for c in rightCrops]
    keep = np.ones((len(left), len(right)), dtype=bool)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if a is not None and b is not None:
                keep[i, j] = np.minimum(a, b).sum() >= .20
    return keep


def chooseMatch(left,right,text,allowedPairs=None):

    left,right,text=unitRows(left),unitRows(right),unitRows(text)
    if allowedPairs is None or not allowedPairs.any():
        allowedPairs = np.ones((len(left), len(right)), dtype=bool)
    i,j = np.where(allowedPairs)
    visual = np.sum(left[i] * right[j], axis=1)
    ls,rs=left@text.T,right@text.T
    combined = visual[:, None] + 2*np.minimum(ls[i], rs[j])
    pair,k=np.unravel_index(np.argmax(combined),combined.shape)
    return int(k),float(visual[pair])


class ZeroShotSolver:
    def __init__(self, names, useColor=True):
        self.useColor = useColor
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch=torch
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.names=sorted(names)
        modelId='openai/clip-vit-base-patch32'
        self.model=CLIPModel.from_pretrained(modelId).to(self.device).eval()
        self.processor=CLIPProcessor.from_pretrained(modelId)
        prompts=[]
        for name in self.names:
            word=DESCRIPTIONS.get(name,name)
            prompts.extend([f'a drawing of {word}',f'{word} printed on a game card',f'a small illustration depicting {word}'])
        vectors=[]
        with torch.inference_mode():
            for start in range(0,len(prompts),64):
                inputs=self.processor(text=prompts[start:start+64],padding=True,truncation=True,return_tensors='pt').to(self.device)
                v=self.model.get_text_features(**inputs)
                v=v if torch.is_tensor(v) else v.pooler_output
                vectors.append(v.float().cpu().numpy())
        self.text=unitRows(unitRows(np.concatenate(vectors)).reshape(len(self.names),3,-1).mean(axis=1))

    def encode(self, crops):
        from PIL import Image
        vectors=[]
        with self.torch.inference_mode():
            for start in range(0,len(crops),24):
                batch=[Image.fromarray(cv2.cvtColor(c,cv2.COLOR_BGR2RGB)) for c in crops[start:start+24]]
                inputs=self.processor(images=batch,return_tensors='pt').to(self.device)
                v=self.model.get_image_features(**inputs)
                v=v if self.torch.is_tensor(v) else v.pooler_output
                vectors.append(v.float().cpu().numpy())
        return unitRows(np.concatenate(vectors))

    def predict(self,image):
        masks=cardMasks(image)
        if len(masks)!=2:

            h,w=image.shape[:2]
            splits=[(image[:,:w//2],image[:,w//2:]),(image[:h//2,:],image[h//2:,:])]
            crops=[squareCrop(c,0,0,c.shape[1],c.shape[0]) for pair in splits for c in pair]
            v=self.encode(crops)@self.text.T
            scores=np.maximum(np.minimum(v[0],v[1]),np.minimum(v[2],v[3]))
            return self.names[int(scores.argmax())],float(scores.max()),'clip split fallback'
        a,b=[iconRegions(image,m) for m in masks]
        if len(a)<3 or len(b)<3:
            v=self.encode([wholeCard(image,m) for m in masks])@self.text.T
            scores=np.minimum(v[0],v[1])
            return self.names[int(scores.argmax())],float(scores.max()),'clip card fallback'

        pairs = colorCandidates(a, b) if self.useColor else np.ones((len(a), len(b)), bool)
        total = pairs.size
        kept = int(pairs.sum())

        if kept == 0:
            pairs[:] = True
            kept = total
        ai = np.flatnonzero(pairs.any(axis=1))
        bi = np.flatnonzero(pairs.any(axis=0))
        vectors = self.encode([a[i] for i in ai] + [b[j] for j in bi])
        k, sim = chooseMatch(vectors[:len(ai)], vectors[len(ai):], self.text,
                              pairs[np.ix_(ai, bi)])

        method = f'clip icon matching ({kept}/{total} pairs; {len(ai)+len(bi)}/{len(a)+len(b)} icons)'
        return self.names[k],sim,method
