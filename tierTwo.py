import csv
import cv2
import numpy as np
import spotit


class TierTwoMatcher:
    def __init__(self, references):
        self.references = references
        self.views = []
        self.detector = cv2.SIFT_create(nfeatures=6000, contrastThreshold=.02)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        yy, xx = np.indices((96, 96))
        self.inside = (xx - 47.5) ** 2 + (yy - 47.5) ** 2 < 40 ** 2
        sources = {}
        with (spotit.ROOT / 'references/originalLabels.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                labels = frozenset(row['Symbols'].split())
                sources.setdefault(labels, spotit.ROOT / 'references/original' / row['ID'])
        detector = cv2.SIFT_create(nfeatures=2200, contrastThreshold=.02)
        for labels, points, desc, center, radius in references:
            gray = spotit.grayscale(spotit.readImage(sources[labels]))
            mask = np.zeros(gray.shape, np.uint8)
            cv2.circle(mask, tuple(np.rint(center).astype(int)), round(radius * .91), 255, -1)
            transform = np.array([[42 / radius, 0, 47.5 - 42 * center[0] / radius],
                                  [0, 42 / radius, 47.5 - 42 * center[1] / radius],
                                  [0, 0, 1]], np.float32)
            patch = cv2.warpPerspective(gray, transform, (96, 96), borderValue=255).astype(np.float32)
            vectors = np.array([self.vector(patch, sigma) for sigma in (1.5, 3, 5)])
            self.views.append((labels, points, desc, center, radius, transform, vectors))
            for sigma in (3, 7, 15):
                smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
                keypoints, descriptors = detector.detectAndCompute(smooth, mask)
                if descriptors is not None:
                    locations = np.array([p.pt for p in keypoints], np.float32)
                    self.views.append((labels, locations, descriptors, center, radius, transform, vectors))

    def vector(self, patch, sigma=1.5):
        values = cv2.GaussianBlur(patch, (0, 0), sigma)[self.inside].copy()
        values -= values.mean()
        return values / max(np.linalg.norm(values), 1e-6)

    def sharedVotes(self, points, desc):
        votes = {}
        for labels, refPoints, refDesc, center, radius in self.references:
            pairs = self.matcher.knnMatch(desc, refDesc, k=2)
            matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .78 * p[1].distance]
            if len(matches) < 16:
                continue
            src = np.array([refPoints[m.trainIdx] for m in matches])
            dst = np.array([points[m.queryIdx] for m in matches])
            H, mask = spotit.fit(src, dst)
            if H is None or mask is None:
                continue
            keep = mask.ravel().astype(bool)
            n1 = int(keep.sum())
            if n1 < 8:
                continue
            H2, mask2 = spotit.fit(src[~keep], dst[~keep])
            if H2 is None or mask2 is None:
                continue
            keep2 = mask2.ravel().astype(bool)
            n2 = int(keep2.sum())
            if n2 < 8:
                continue
            common = src[~keep][keep2]
            a, b = common.min(axis=0), common.max(axis=0)
            probe = np.array([(a + b) / 2, a, b], np.float32)[None]
            first = cv2.perspectiveTransform(probe, H)[0]
            second = cv2.perspectiveTransform(probe, H2)[0]
            if not np.isfinite(first).all() or not np.isfinite(second).all():
                continue
            spread = max(np.linalg.norm(first[2] - first[1]), np.linalg.norm(second[2] - second[1]), 12)
            if np.linalg.norm(first[0] - second[0]) < .7 * spread:
                continue
            for name in labels:
                votes.setdefault(name, []).append(min(n1, n2))
        ranked = sorted([(sum(sorted(v, reverse=True)[:4]), name, len(v))
                         for name, v in votes.items()], reverse=True)
        if len(ranked) >= 2 and ranked[0][0] >= 32 and ranked[0][0] > 2 * ranked[1][0] and ranked[0][2] >= 3:
            return ranked[0][1], ranked[0][0]
        return '', 0

    def predict(self, image):
        gray = spotit.grayscale(image)
        detect = gray
        if gray.mean() < 70:
            detect = np.rint(np.sqrt(gray.astype(np.float32) / 255) * 255).astype(np.uint8)
        keypoints, desc = self.detector.detectAndCompute(detect, None)
        if desc is None or len(desc) < 2:
            return '', 0
        points = np.array([p.pt for p in keypoints], np.float32)
        candidates = []
        for labels, refPoints, refDesc, center, radius, transform, vectors in self.views:
            pairs = self.matcher.knnMatch(refDesc, desc, k=2)
            unique = {}
            for pair in sorted(pairs, key=lambda p: p[0].distance):
                if len(pair) == 2 and pair[0].distance < .78 * pair[1].distance:
                    unique.setdefault(pair[0].trainIdx, pair[0])
            matches = list(unique.values())
            if len(matches) < 6:
                continue
            src = np.array([refPoints[m.queryIdx] for m in matches])
            dst = np.array([points[m.trainIdx] for m in matches])
            H, mask = spotit.fit(src, dst)
            if H is None or mask is None:
                continue
            keep = mask.ravel().astype(bool)
            count = int(keep.sum())
            if count < 6:
                continue
            coverage = cv2.contourArea(cv2.convexHull(src[keep])) / (np.pi * radius ** 2)
            if coverage < .075:
                continue
            probes = np.array([center, center + [radius, 0], center + [0, radius]], np.float32)
            projected = cv2.perspectiveTransform(probes[None], H)[0]
            if not np.isfinite(projected).all():
                continue
            location = projected[0]
            r = float(np.mean(np.linalg.norm(projected[1:] - location, axis=1)))
            h, w = gray.shape
            if not (0 <= location[0] < w and 0 <= location[1] < h and 15 < r < max(h, w)):
                continue
            try:
                warp = transform @ np.linalg.inv(H)
            except np.linalg.LinAlgError:
                continue
            patch = cv2.warpPerspective(gray, warp, (96, 96), borderValue=255).astype(np.float32)
            correlation = float(np.max(vectors @ self.vector(patch)))
            if correlation < .15:
                continue
            evidence = correlation * np.log1p(count)
            candidates.append((evidence, labels, location, r, count, correlation))
        best = None
        for i, a in enumerate(candidates):
            for b in candidates[i + 1:]:
                if np.linalg.norm(a[2] - b[2]) < .65 * min(a[3], b[3]):
                    continue
                common = a[1] & b[1]
                if len(common) != 1:
                    continue
                value = min(a[0], b[0]) + .15 * (a[0] + b[0])
                if best is None or value > best[0]:
                    best = (value, next(iter(common)), min(a[4], b[4]), min(a[5], b[5]))
        if best is None or best[3] < .4:
            name, score = self.sharedVotes(points, desc)
            if name:
                return name, score
        return (best[1], best[2]) if best else ('', 0)
