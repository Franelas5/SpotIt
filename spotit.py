import argparse
import csv
import hashlib
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
cv2.setNumThreads(4)
sift = cv2.SIFT_create(nfeatures=2200)
matcher = cv2.BFMatcher(cv2.NORM_L2)


def imageFiles(folder):
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def readImage(path, maxSide=1000):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError('Cannot read ' + str(path))
    h, w = image.shape[:2]
    if max(h, w) > maxSide:
        scale = maxSide / max(h, w)
        image = cv2.resize(image, (round(w * scale), round(h * scale)))
    return image


def grayscale(image):
    return np.mean(image, axis=2).astype(np.uint8)


def referenceMask(gray):
    smooth = cv2.GaussianBlur(gray, (5, 5), 1)
    size = min(gray.shape)
    circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, 1.5, size * .6,
                               param1=100, param2=35,
                               minRadius=int(size * .19), maxRadius=int(size * .49))
    if circles is None:
        raise ValueError('Card circle not found')
    x, y, r = circles[0, 0]
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.circle(mask, (round(x), round(y)), round(r * .91), 255, -1)
    return mask, np.array([x, y], dtype=np.float32), float(r)


def features(gray, mask=None):
    points, descriptors = sift.detectAndCompute(gray, mask)
    return np.array([p.pt for p in points], dtype=np.float32), descriptors


def goodMatches(d1, d2):
    if d1 is None or d2 is None or len(d2) < 2:
        return []
    pairs = matcher.knnMatch(d1, d2, k=2)
    return [p[0] for p in pairs if len(p) == 2 and p[0].distance < .78 * p[1].distance]


def loadOriginal(useExtra=False):
    if useExtra:
        with np.load(ROOT / 'references/extraFeatures.npz', allow_pickle=False) as data:
            digest = hashlib.sha256((ROOT / 'references/originalLabels.csv').read_bytes()).hexdigest()
            if str(data['labelsDigest']) != digest or str(data['cvVersion']) != cv2.__version__:
                raise ValueError('Rebuild extra references')
            return [(frozenset(data[f'labels{i}'].tolist()), data[f'points{i}'],
                     data[f'desc{i}'], data[f'center{i}'], float(data[f'radius{i}']))
                    for i in range(int(data['count']))]
    references = []
    seen = set()
    with (ROOT / 'references/originalLabels.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            labels = frozenset(row['Symbols'].split())
            if labels in seen:
                continue
            seen.add(labels)
            gray = grayscale(readImage(ROOT / 'references/original' / row['ID']))
            mask, center, radius = referenceMask(gray)
            pts, desc = features(gray, mask)
            references.append((labels, pts, desc, center, radius))
    return references


def fit(src, dst):
    if len(src) < 4:
        return None, None
    return cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 4.0)


def originalPrediction(points, desc, references, shape, uniqueMatches=False):
    candidates = []
    for labels, refPoints, refDesc, center, radius in references:
        matches = goodMatches(refDesc, desc)
        if uniqueMatches:
            unique = {}
            for match in sorted(matches, key=lambda item: item.distance):
                unique.setdefault(match.trainIdx, match)
            matches = list(unique.values())
        if len(matches) < 8:
            continue
        src = np.array([refPoints[m.queryIdx] for m in matches])
        dst = np.array([points[m.trainIdx] for m in matches])
        H, inliers = fit(src, dst)
        if H is None or inliers is None:
            continue
        selected = inliers.ravel().astype(bool)
        count = int(selected.sum())
        if count < 8:
            continue
        hull = cv2.convexHull(src[selected])
        coverage = cv2.contourArea(hull) / (np.pi * radius ** 2)
        if coverage < .075:
            continue
        probes = np.array([center, center + [radius, 0], center + [0, radius]], np.float32)
        projected = cv2.perspectiveTransform(probes[None], H)[0]
        if not np.isfinite(projected).all():
            continue
        location = projected[0]
        r = float(np.mean(np.linalg.norm(projected[1:] - location, axis=1)))
        h, w = shape
        if not (0 <= location[0] < w and 0 <= location[1] < h and 15 < r < max(h,w)):
            continue
        candidates.append((count, labels, location, r))
    candidates.sort(key=lambda x: x[0], reverse=True)
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            if np.linalg.norm(a[2] - b[2]) < .65 * min(a[3], b[3]):
                continue
            common = a[1] & b[1]
            if len(common) == 1:
                return next(iter(common)), min(a[0], b[0])
    return '', 0


def loadTier3(allowed):
    references = []
    for path in imageFiles(ROOT / 'references/tier3'):
        name = path.stem.lower()
        if name not in allowed:
            raise ValueError('Unknown class: ' + path.name)
        points, desc = features(grayscale(readImage(path)))
        references.append((name, points, desc))
    missing = allowed - {ref[0] for ref in references}
    if missing:
        print(f'Tier 3: {len(allowed)-len(missing)}/{len(allowed)} classes | Missing: ' + ', '.join(sorted(missing)))
    return references


def oneShotPrediction(points, desc, references):
    bestName, bestScore = '', 0
    for name, refPoints, refDesc in references:
        matches = goodMatches(desc, refDesc)
        if len(matches) < 8:
            continue
        src = np.array([refPoints[m.trainIdx] for m in matches])
        dst = np.array([points[m.queryIdx] for m in matches])
        H, inliers = fit(src, dst)
        if H is None or inliers is None:
            continue
        keep = inliers.ravel().astype(bool)
        n1 = int(keep.sum())
        if n1 < 4:
            continue
        first = dst[keep]
        location = first.mean(axis=0)
        radius = max(12, np.max(np.linalg.norm(first - location, axis=1)) * 1.25)
        remaining = ~keep & (np.linalg.norm(dst - location, axis=1) > radius)
        H2, second = fit(src[remaining], dst[remaining])
        if H2 is None or second is None:
            continue
        n2 = int(second.sum())
        score = min(n1, n2)
        if score >= 4 and score > bestScore:
            bestName, bestScore = name, score
    return bestName, bestScore


def classNames():
    groups = {}
    for section in (ROOT / 'classNames.txt').read_text().strip().split('\n\n'):
        heading, names = section.split(':\n', 1)
        groups[heading.split()[0]] = set(names.strip().split(', '))
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--tier', choices=['tier1','tier2','tier3','tier4','mixed'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extra-views', dest='extraViews', action='store_true')
    args = parser.parse_args()
    classes = classNames()
    original = loadOriginal(useExtra=args.extraViews) if args.tier in ('tier1','tier2','mixed') else []
    parks = loadTier3(classes['tier3']) if args.tier in ('tier3','mixed') else []
    robust = None
    if args.tier == 'tier2':
        from tierTwo import TierTwoMatcher
        robust = TierTwoMatcher(original)
    if args.tier == 'tier3' and not parks:
        parser.error('Add Tier 3 references')
    paths = imageFiles(args.folder)
    if not paths:
        parser.error('No images found')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    zero = None
    with args.output.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ID', 'Class'])
        for path in paths:
            image = readImage(path, 1600 if robust else 1000)
            name, score = '', 0
            method = 'SIFT'
            if robust:
                name, score = robust.predict(image)
                method = 'SIFT NCC'
            elif original or parks:
                gray = grayscale(image)
                pts, desc = features(gray)
                name, score = originalPrediction(pts, desc, original, gray.shape, uniqueMatches=args.extraViews)
                if not name and parks:
                    name, score = oneShotPrediction(pts, desc, parks)
            if not name and args.tier in ('tier4', 'mixed'):
                if zero is None:
                    from zeroShot import ZeroShotSolver
                    zero = ZeroShotSolver(classes[args.tier])
                name, score, method = zero.predict(image)
            if not name:
                failed += 1
            writer.writerow([path.name, name])
            print(path.name, name or 'Unknown', method + ':', score, flush=True)
    print(f'{len(paths)} images | {failed} unknown | Saved: {args.output}')
    if failed:
        print('Some predictions are blank')


if __name__ == '__main__':
    main()
