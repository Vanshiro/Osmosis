#include "keyboardDetection.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// ==================================================================
// Overview
//
// The previous versions found the SPACING between key boundaries by
// voting across many horizontal scan lines. This version keeps that
// voting (it's still the most reliable way to get a global spacing and
// tilt estimate cheaply), but changes what happens next:
//
//   1. Row-vote as before, but track PER-EDGE confidence (how many
//      rows agreed this exact boundary exists, and how well its
//      neighboring gaps match the voted spacing) -- not just a single
//      aggregate spacing confidence. Edges are also allowed to be
//      several pixels wide (a real seam can be blurred, shadowed, or
//      double-struck), so we detect RUNS above threshold, not single-
//      pixel peaks.
//
//   2. Pick the single most confident edge as an anchor. Refine it
//      with a colour- and width-bounded flood fill (a BFS over pixels)
//      that walks up and down from a seed point, only accepting a
//      neighbour if it (a) stays within a narrow band around the
//      predicted line -- narrow enough that a black key's own dark top
//      surface, which can be just as dark as the shadowed seam between
//      two white keys, can never be absorbed -- and (b) has a similar
//      colour to what's already in the mask. This gives one very
//      precise local measurement of the true tilt.
//
//   3. Grow the two white keys bordering that anchor edge the same
//      way (BFS bounded by the neighbouring edges instead of a width
//      limit), which both verifies the anchor edge is real (it has two
//      well-formed white keys on either side) and gives an actual
//      measured center for each, rather than a purely geometric one.
//
//   4. Check for a black key in the gaps around the anchor (a real
//      octave always has one in most transitions -- only the E-F and
//      B-C transitions don't), and match that local pattern against
//      the canonical 7-gap repeat to find out exactly which transition
//      the anchor sits on. That rotation is what turns "an edge with a
//      spacing" into "the boundary between D and E", etc.
//
//   5. Copy-paste the pattern (spacing + tilt + black-key layout)
//      outward from the anchor across the whole frame, lightly
//      confirming each predicted position against the row-voted edges
//      where possible and leaving positions unconfirmed (but still
//      reported) where the row scan didn't reach -- occlusion no
//      longer means "no keyboard", just "some keys are estimated
//      rather than measured".
//
//   6. Once every key's x-position is known, find the true TOP of the
//      keyboard by walking each key's own column upward (-y) until the
//      colour changes -- reusing the same idea as before, just now
//      anchored on the copy-pasted layout instead of a coarse band
//      edge.
//
// Row scanning itself is denser than a fixed 25 lines (it scales with
// how tall the search band actually is) and is occlusion-tolerant per
// row: a row scan first tries the full width, and only falls back to
// independent overlapping chunks if that fails, so a hand across part
// of one scan line costs that line a little confidence, not the whole
// detection.
// ==================================================================

namespace kbv3
{

// ------------------------------------------------------------------
// Parameters. As in the previous versions: real, fixed piano geometry
// and stated confidence-interval widths are named constants; anything
// that can be computed from the image or the current spacing estimate
// is computed, not guessed.
// ------------------------------------------------------------------
struct DetectionParams
{
    // --- Where to look ---
    double searchTopFraction  = 0.55;
    int    searchBottomMargin = 5;

    // --- Row scan density ---
    // Rows are generated to tile the search band at roughly one every
    // rowSpacingPx pixels (bounded to [minScanRows, maxScanRows]),
    // rather than a fixed count -- a tall search band gets more votes
    // and finer tilt resolution, a short one doesn't waste time.
    double rowSpacingPx  = 4.0;
    int    rowThickness  = 3;
    int    minScanRows   = 15;
    int    maxScanRows   = 80;

    // --- Occlusion-tolerant chunk fallback (per row, and reused for
    // the black-key contrast band) ---
    double chunkWidthFraction   = 0.35;
    double chunkOverlapFraction = 0.60;

    // --- Pixel noise model -- most tolerances below are a stated
    // multiple of this single number ---
    double pixelNoiseStdDev      = 1.0;
    double noiseConfidenceFactor = 3.0;

    double smoothingRadiusFraction = 0.05;
    double minGapFraction = 0.01;
    double maxGapFraction = 0.20;
    int    minGapsPerRow  = 3;

    // A run is kept once its peak clears the real (Otsu) threshold,
    // but is allowed to extend outward while the profile stays above
    // this fraction of that threshold -- this is what lets a genuinely
    // wide/blurred boundary be reported at its real width instead of
    // being clipped to wherever the strict threshold happens to cross.
    double edgeRunExtensionFraction = 0.5;

    // --- Edge BFS (grows a single edge's own precise line) ---
    double edgeBfsColorTolerance      = 18.0; // BGR Euclidean distance
    int    edgeBfsPerpHalfWidthDivisor = 6;    // half-width = spacing / this
    int    edgeBfsRefineIterations    = 3;

    // --- Key-region BFS (grows one white key's interior) ---
    double keyBfsColorTolerance    = 22.0;
    int    keyBfsBoundaryMarginPx  = 2; // stay this far inside the bounding edges

    // --- Real piano geometry ---
    double blackToWhiteKeyWidthRatio      = 0.57;
    double blackKeyLengthRatio            = 0.62;
    double blackKeyWidthToleranceFraction = 0.30;

    // How many gaps out from the anchor, each direction, to gather
    // black-key evidence for before trusting the pattern rotation.
    int patternWindowRadius = 4;

    // --- Top-edge (contact line) tracing ---
    double traceColumnHalfWidthFraction    = 0.15;
    double traceBlackColumnWidthFraction   = 0.60;
    double traceWhiteBaselineDepthFraction = 0.75;
    double traceBlackBaselineDepthFraction = 0.60;
    double traceBaselinePatchFraction      = 0.08;
    double traceMinRunFraction             = 0.10;
    double traceSearchHeightFraction       = 1.00;
    double traceMinSuccessFraction         = 0.50;
    int    traceSearchGrowthAttempts       = 3;

    // --- Video calibration retry policy ---
    int    burstSize               = 5;
    int    maxAttempts             = 40;
    double minAcceptableConfidence = 0.5;
};

// A standard octave's white-key transitions, starting at C-D: whether
// a black key sits in that transition. Only E-F and B-C have none.
// Index i is also "the white key that starts gap i" via notes[i]
// below -- the two arrays are two views of the same seven positions.
constexpr bool kOctaveBlackKeyPattern[7] = { true, true, false, true, true, true, false };
constexpr char kOctaveWhiteNoteNames[7]  = { 'C', 'D', 'E', 'F', 'G', 'A', 'B' };

constexpr double kMadToStdDev = 1.4826;
constexpr double kPi = 3.14159265358979323846;

// ==================================================================
// Basic image / signal utilities (shared groundwork, same as before)
// ==================================================================

cv::Mat toGray(const cv::Mat& frame)
{
    cv::Mat gray;
    if (frame.channels() == 3)
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    else
        gray = frame.clone();
    return gray;
}

// Per-pixel temporal median across a short burst -- removes hands,
// cursors, and overlays without needing a clean frame.
cv::Mat medianFrame(const std::vector<cv::Mat>& frames)
{
    if (frames.empty())
        return cv::Mat();
    if (frames.size() == 1)
        return frames.front().clone();

    const cv::Mat& first = frames.front();
    for (const cv::Mat& f : frames)
        if (f.size() != first.size() || f.type() != first.type() || f.depth() != CV_8U)
            return first.clone();

    cv::Mat out = first.clone();
    const int n = static_cast<int>(frames.size());
    const int valuesPerRow = first.cols * first.channels();

    std::vector<const uchar*> rows(n, nullptr);
    std::vector<uchar> samples(n, 0);

    for (int y = 0; y < first.rows; ++y)
    {
        for (int k = 0; k < n; ++k)
            rows[k] = frames[k].ptr<uchar>(y);

        uchar* dst = out.ptr<uchar>(y);
        for (int i = 0; i < valuesPerRow; ++i)
        {
            for (int k = 0; k < n; ++k)
                samples[k] = rows[k][i];
            std::nth_element(samples.begin(), samples.begin() + n / 2, samples.end());
            dst[i] = samples[n / 2];
        }
    }
    return out;
}

std::vector<double> verticalEdgeProfile(const cv::Mat& gray, int yStart, int yEnd)
{
    CV_Assert(gray.type() == CV_8UC1);
    std::vector<double> profile(gray.cols, 0.0);

    yStart = std::max(1, yStart);
    yEnd   = std::min(gray.rows - 1, yEnd);
    if (yEnd <= yStart) return profile;

    for (int y = yStart; y < yEnd; ++y)
    {
        const uchar* row = gray.ptr<uchar>(y);
        for (int x = 1; x < gray.cols - 1; ++x)
            profile[x] += std::abs(static_cast<double>(row[x + 1]) - static_cast<double>(row[x - 1]));
    }
    const double norm = 1.0 / (yEnd - yStart);
    for (double& v : profile) v *= norm;
    return profile;
}

std::vector<double> brightnessProfile(const cv::Mat& gray, int yStart, int yEnd)
{
    std::vector<double> profile(gray.cols, 0.0);
    yStart = std::max(0, yStart);
    yEnd   = std::min(gray.rows, yEnd);
    if (yEnd <= yStart) return profile;

    for (int y = yStart; y < yEnd; ++y)
    {
        const uchar* row = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x)
            profile[x] += row[x];
    }
    const double norm = 1.0 / (yEnd - yStart);
    for (double& v : profile) v *= norm;
    return profile;
}

std::vector<double> slidingWindowAverage(const std::vector<double>& input, int radius)
{
    const int n = static_cast<int>(input.size());
    std::vector<double> output(n, 0.0);
    if (n == 0) return output;

    radius = std::max(0, radius);
    if (radius == 0) return input;

    std::vector<double> prefix(n + 1, 0.0);
    for (int i = 0; i < n; ++i) prefix[i + 1] = prefix[i] + input[i];

    for (int i = 0; i < n; ++i)
    {
        const int left  = std::max(0, i - radius);
        const int right = std::min(n - 1, i + radius);
        output[i] = (prefix[right + 1] - prefix[left]) / (right - left + 1);
    }
    return output;
}

double otsuThreshold(const std::vector<double>& values, int bins = 256)
{
    if (values.empty()) return 0.0;
    const double minV = *std::min_element(values.begin(), values.end());
    const double maxV = *std::max_element(values.begin(), values.end());
    if (maxV <= minV) return minV;

    const double scale = (bins - 1) / (maxV - minV);
    std::vector<int> histogram(bins, 0);
    for (double v : values)
        ++histogram[std::clamp(static_cast<int>((v - minV) * scale), 0, bins - 1)];

    std::vector<double> binCenters(bins);
    for (int i = 0; i < bins; ++i) binCenters[i] = minV + (i + 0.5) / scale;

    const int total = static_cast<int>(values.size());
    double sumAll = 0.0;
    for (int i = 0; i < bins; ++i) sumAll += binCenters[i] * histogram[i];

    double sumBackground = 0.0;
    int weightBackground = 0;
    double bestVariance = -1.0;
    int bestBin = 0;

    for (int i = 0; i < bins; ++i)
    {
        weightBackground += histogram[i];
        if (weightBackground == 0) continue;
        int weightForeground = total - weightBackground;
        if (weightForeground == 0) break;

        sumBackground += binCenters[i] * histogram[i];
        double meanBackground = sumBackground / weightBackground;
        double meanForeground = (sumAll - sumBackground) / weightForeground;
        double diff = meanBackground - meanForeground;
        double betweenClassVariance = static_cast<double>(weightBackground) * weightForeground * diff * diff;

        if (betweenClassVariance > bestVariance) { bestVariance = betweenClassVariance; bestBin = i; }
    }
    return binCenters[bestBin];
}

double medianOf(std::vector<double> values)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

double madOf(const std::vector<double>& values, double median)
{
    if (values.empty()) return 0.0;
    std::vector<double> deviations;
    deviations.reserve(values.size());
    for (double v : values) deviations.push_back(std::abs(v - median));
    return medianOf(deviations);
}

std::vector<int> findPeaks(const std::vector<double>& profile, double threshold, int minDistance)
{
    std::vector<int> candidates;
    if (profile.size() < 3) return candidates;
    minDistance = std::max(1, minDistance);

    for (int x = 1; x < (int)profile.size() - 1; ++x)
    {
        if (profile[x] < threshold) continue;
        if (profile[x] < profile[x - 1] || profile[x] < profile[x + 1]) continue;
        candidates.push_back(x);
    }

    std::vector<int> selected;
    for (int c : candidates)
    {
        if (selected.empty()) { selected.push_back(c); continue; }
        if (c - selected.back() >= minDistance) { selected.push_back(c); continue; }
        if (profile[c] > profile[selected.back()]) selected.back() = c;
    }
    return selected;
}

int refinePeakOnRawProfile(const std::vector<double>& rawProfile, int candidateX, int window)
{
    if (rawProfile.empty()) return candidateX;
    candidateX = std::clamp(candidateX, 0, static_cast<int>(rawProfile.size()) - 1);

    int start = std::max(0, candidateX - window);
    int end   = std::min(static_cast<int>(rawProfile.size()) - 1, candidateX + window);

    int bestX = candidateX;
    double bestValue = rawProfile[candidateX];
    for (int x = start; x <= end; ++x)
        if (rawProfile[x] > bestValue) { bestValue = rawProfile[x]; bestX = x; }
    return bestX;
}

int adaptiveSmoothingRadius(double keySpacing, const DetectionParams& params)
{
    if (keySpacing <= 0.0) return 0;
    const double desired = keySpacing * params.smoothingRadiusFraction;
    const double nyquistCeiling = keySpacing / 2.0 - 1.0;
    const double radius = std::min(desired, std::max(1.0, nyquistCeiling));
    return std::max(1, static_cast<int>(std::round(radius)));
}

// One rough single pass over the whole band, used only to seed the
// smoothing radius and peak spacing for the real per-row scans.
double estimateRoughSpacing(const cv::Mat& gray, int yStart, int yEnd, const DetectionParams& params)
{
    auto profile  = verticalEdgeProfile(gray, yStart, yEnd);
    auto smoothed = slidingWindowAverage(profile, 1);

    double threshold = otsuThreshold(smoothed);
    if (threshold <= 0.0) return 0.0;

    auto peaks = findPeaks(smoothed, threshold, 2);
    if (peaks.size() < 2) return 0.0;

    const double minGap = gray.cols * params.minGapFraction;
    const double maxGap = gray.cols * params.maxGapFraction;

    std::vector<double> gaps;
    for (size_t i = 1; i < peaks.size(); ++i)
    {
        double d = peaks[i] - peaks[i - 1];
        if (d >= minGap && d <= maxGap) gaps.push_back(d);
    }
    return gaps.empty() ? 0.0 : medianOf(gaps);
}

// Tiles [0, 1 - segmentFraction] with a fixed overlap ratio, guaranteeing
// the final segment always reaches the far end. Used both for occlusion-
// tolerant chunking (columns) and, unchanged from before, would be used
// for band tiling (rows) if this version scanned multi-row bands.
std::vector<double> generateSegmentStartFractions(double segmentFraction, double overlapFraction)
{
    std::vector<double> starts;
    const double stride = segmentFraction * (1.0 - overlapFraction);
    const double lastStart = 1.0 - segmentFraction;

    if (stride <= 0.0 || lastStart <= 0.0) { starts.push_back(0.0); return starts; }

    for (double s = 0.0; s <= lastStart + 1e-9; s += stride) starts.push_back(s);
    if (starts.empty() || starts.back() < lastStart - 1e-9) starts.push_back(lastStart);
    return starts;
}

// ------------------------------------------------------------------
// Generic robust line fit, used for BOTH senses in this file: an
// edge's x as a function of y (tilt), and the contact line's y as a
// function of x. The math doesn't care which axis is "independent";
// only the caller's interpretation of at(t) does.
// ------------------------------------------------------------------
struct LineFit
{
    bool   valid = false;
    double slope = 0.0;
    double intercept = 0.0;
    int    sampleCount = 0; // points actually used (post outlier-rejection)
    int    inputCount  = 0; // points offered
    double at(double t) const { return slope * t + intercept; }
};

LineFit leastSquaresFit(const std::vector<std::pair<double, double>>& points)
{
    LineFit fit;
    if (points.empty()) return fit;

    if (points.size() == 1)
    {
        fit.valid = true;
        fit.intercept = points[0].second;
        fit.sampleCount = fit.inputCount = 1;
        return fit;
    }

    const double n = static_cast<double>(points.size());
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (auto& p : points) { sx += p.first; sy += p.second; sxx += p.first * p.first; sxy += p.first * p.second; }

    const double denom = n * sxx - sx * sx;
    fit.valid = true;
    fit.sampleCount = fit.inputCount = static_cast<int>(points.size());

    if (std::abs(denom) < 1e-9) { fit.intercept = sy / n; return fit; }

    fit.slope = (n * sxy - sx * sy) / denom;
    fit.intercept = (sy - fit.slope * sx) / n;
    return fit;
}

// Fit -> drop points whose residual is more than noiseConfidenceFactor
// (MAD-based) standard deviations from the median residual -> refit.
LineFit fitLineRobust(const std::vector<std::pair<double, double>>& points, const DetectionParams& params)
{
    if (points.size() < 3) return leastSquaresFit(points);

    LineFit provisional = leastSquaresFit(points);
    std::vector<double> residuals;
    for (auto& p : points) residuals.push_back(p.second - provisional.at(p.first));

    const double med = medianOf(residuals);
    const double spread = kMadToStdDev * madOf(residuals, med);
    const double cutoff = params.noiseConfidenceFactor * std::max(spread, params.pixelNoiseStdDev);

    std::vector<std::pair<double, double>> inliers;
    for (size_t i = 0; i < points.size(); ++i)
        if (std::abs(residuals[i] - med) <= cutoff) inliers.push_back(points[i]);
    if (inliers.size() < 2) inliers = points;

    LineFit fit = leastSquaresFit(inliers);
    fit.inputCount = static_cast<int>(points.size());
    return fit;
}

// Same robust fit, plus a believability cap on the slope: if the
// resulting line implies more rise/run than maxSlopeRun across
// independentRange, the fit is being dragged by bad points rather than
// real geometry, so fall back to a flat line at the median value.
LineFit fitLineRobustCapped(
    const std::vector<std::pair<double, double>>& samples,
    double independentRange,
    double maxSlopeRun,
    const DetectionParams& params,
    std::vector<std::pair<double, double>>& outInliers)
{
    outInliers.clear();
    LineFit fit;

    if (samples.size() < 2)
    {
        if (samples.size() == 1)
        {
            outInliers = samples;
            fit.valid = true;
            fit.intercept = samples[0].second;
            fit.sampleCount = fit.inputCount = 1;
        }
        return fit;
    }

    LineFit provisional = leastSquaresFit(samples);
    std::vector<double> residuals;
    for (auto& s : samples) residuals.push_back(s.second - provisional.at(s.first));

    const double med = medianOf(residuals);
    const double spread = kMadToStdDev * madOf(residuals, med);
    const double cutoff = params.noiseConfidenceFactor * std::max(spread, params.pixelNoiseStdDev);

    for (size_t i = 0; i < samples.size(); ++i)
        if (std::abs(residuals[i] - med) <= cutoff) outInliers.push_back(samples[i]);
    if (outInliers.size() < 2) outInliers = samples;

    fit = leastSquaresFit(outInliers);
    fit.inputCount = static_cast<int>(samples.size());

    if (fit.valid && std::abs(fit.slope) * independentRange > maxSlopeRun)
    {
        std::vector<double> ys;
        for (auto& s : outInliers) ys.push_back(s.second);
        fit.slope = 0.0;
        fit.intercept = medianOf(ys);
    }
    return fit;
}

// ==================================================================
// 1. Multi-pixel-wide edge detection
//
// A real boundary is often several pixels wide (motion blur, a shadow
// on both sides of a physical seam, JPEG ringing) rather than one
// sharp spike. This reports the whole contiguous run above threshold
// -- its energy-weighted centroid AND its width -- instead of
// collapsing it to a single sample the way plain peak-finding does.
// ==================================================================
struct EdgeRun
{
    int    start = 0;
    int    end   = 0; // inclusive
    double center = 0.0;
    double strength = 0.0; // peak profile value within the run
};

double edgeRunWidth(const EdgeRun& run) { return static_cast<double>(run.end - run.start + 1); }

EdgeRun computeRunStats(const std::vector<double>& profile, int start, int end)
{
    EdgeRun run;
    run.start = start;
    run.end = end;

    double weightSum = 0.0, weightedX = 0.0, peak = 0.0;
    for (int i = start; i <= end; ++i)
    {
        weightSum += profile[i];
        weightedX += profile[i] * i;
        peak = std::max(peak, profile[i]);
    }
    run.center = weightSum > 0.0 ? weightedX / weightSum : (start + end) / 2.0;
    run.strength = peak;
    return run;
}

std::vector<EdgeRun> findEdgeRuns(const std::vector<double>& profile, double threshold, int minDistance)
{
    std::vector<EdgeRun> runs;
    const int n = static_cast<int>(profile.size());
    if (n < 3) return runs;
    minDistance = std::max(1, minDistance);

    int x = 1;
    while (x < n - 1)
    {
        if (profile[x] < threshold) { ++x; continue; }

        int start = x;
        while (x < n - 1 && profile[x] >= threshold) ++x;
        int end = x - 1;

        EdgeRun run = computeRunStats(profile, start, end);

        // The same physical boundary sometimes dips below threshold at
        // its midpoint and splits into two runs -- merge anything whose
        // centers land closer together than minDistance.
        if (!runs.empty() && (run.center - runs.back().center) < minDistance)
            runs.back() = computeRunStats(profile, runs.back().start, run.end);
        else
            runs.push_back(run);
    }
    return runs;
}

// ==================================================================
// 2. Row scanning: full-width first, occlusion-tolerant chunk fallback
// ==================================================================
struct RowEdgeScan
{
    int y = 0;
    std::vector<EdgeRun> runs; // in this row's OWN x coordinates (chunks re-offset before returning)
};

RowEdgeScan scanRowForEdges(const cv::Mat& gray, int rowY, double roughSpacing, const DetectionParams& params)
{
    RowEdgeScan scan;
    scan.y = rowY;

    const int yStart = std::max(1, rowY - params.rowThickness / 2);
    const int yEnd   = std::min(gray.rows - 1, rowY + params.rowThickness / 2 + 1);
    if (yEnd <= yStart) return scan;

    auto raw = verticalEdgeProfile(gray, yStart, yEnd);
    const int radius = adaptiveSmoothingRadius(roughSpacing, params);
    auto smoothed = slidingWindowAverage(raw, radius);

    double threshold = otsuThreshold(smoothed);
    if (threshold <= 0.0) return scan;

    const int minPeakDistance = roughSpacing > 0.0
        ? std::max(2, static_cast<int>(std::round(roughSpacing * 0.45)))
        : 2;

    const double runThreshold = threshold * params.edgeRunExtensionFraction;
    auto runs = findEdgeRuns(smoothed, runThreshold, minPeakDistance);

    std::vector<EdgeRun> confirmed;
    for (auto& r : runs)
        if (r.strength >= threshold) confirmed.push_back(r);

    const int refinementWindow = std::max(1, radius * 2);
    for (auto& r : confirmed)
        r.center = refinePeakOnRawProfile(raw, static_cast<int>(std::round(r.center)), refinementWindow);

    scan.runs = std::move(confirmed);
    return scan;
}

// Tries the full row first (cheap, correct whenever nothing occludes
// it); if that yields too few edges, falls back to independent
// overlapping column chunks so a hand across part of this one scan
// line costs this line some confidence, not the whole line.
RowEdgeScan scanRowForEdgesOcclusionTolerant(const cv::Mat& gray, int rowY, double roughSpacing, const DetectionParams& params)
{
    RowEdgeScan full = scanRowForEdges(gray, rowY, roughSpacing, params);
    if ((int)full.runs.size() >= params.minGapsPerRow + 1)
        return full;

    const int w = gray.cols;
    const auto chunkStarts = generateSegmentStartFractions(params.chunkWidthFraction, params.chunkOverlapFraction);

    std::vector<EdgeRun> merged;
    for (double startFrac : chunkStarts)
    {
        int chunkW = static_cast<int>(w * params.chunkWidthFraction);
        int xStart = static_cast<int>(w * startFrac);
        int xEnd = std::min(w, xStart + chunkW);
        if (xEnd - xStart < 20) continue;

        cv::Mat chunk = gray(cv::Range::all(), cv::Range(xStart, xEnd));
        RowEdgeScan chunkScan = scanRowForEdges(chunk, rowY, roughSpacing, params);
        for (auto& r : chunkScan.runs) { r.start += xStart; r.end += xStart; r.center += xStart; }
        merged.insert(merged.end(), chunkScan.runs.begin(), chunkScan.runs.end());
    }

    std::sort(merged.begin(), merged.end(), [](const EdgeRun& a, const EdgeRun& b) { return a.center < b.center; });

    const double mergeDist = roughSpacing > 0.0 ? roughSpacing * 0.25 : 3.0;
    std::vector<EdgeRun> deduped;
    for (auto& r : merged)
    {
        if (!deduped.empty() && (r.center - deduped.back().center) < mergeDist)
        {
            if (r.strength > deduped.back().strength) deduped.back() = r;
        }
        else deduped.push_back(r);
    }

    RowEdgeScan result;
    result.y = rowY;
    result.runs = std::move(deduped);
    return result;
}

std::vector<int> generateScanRowYs(int searchTop, int searchBottom, const DetectionParams& params)
{
    std::vector<int> ys;
    const int span = searchBottom - searchTop;
    if (span <= 1) return ys;

    int rows = std::clamp(static_cast<int>(std::round(span / params.rowSpacingPx)) + 1, params.minScanRows, params.maxScanRows);
    rows = std::min(rows, span);
    if (rows < 2) rows = std::min(2, span);

    for (int i = 0; i < rows; ++i)
    {
        double t = rows > 1 ? static_cast<double>(i) / (rows - 1) : 0.0;
        ys.push_back(searchTop + static_cast<int>(std::round(t * (span - 1))));
    }
    return ys;
}

// ==================================================================
// 3. Spacing vote (unchanged idea: bin gaps at a noise-derived width,
// take the winning bin + neighbors, report the median)
// ==================================================================
struct SpacingVote
{
    double spacing = 0.0;
    int    supportingVotes = 0;
    int    totalVotes = 0;
    double agreement = 0.0;
};

SpacingVote voteOnSpacing(const std::vector<double>& allGaps, const DetectionParams& params)
{
    SpacingVote vote;
    vote.totalVotes = static_cast<int>(allGaps.size());
    if (allGaps.empty()) return vote;

    const double gapNoiseStdDev = std::sqrt(2.0) * params.pixelNoiseStdDev;
    const double binWidth = std::max(0.5, params.noiseConfidenceFactor * gapNoiseStdDev);
    const double minGap = *std::min_element(allGaps.begin(), allGaps.end());

    std::unordered_map<int, std::vector<double>> bins;
    for (double g : allGaps) bins[static_cast<int>(std::floor((g - minGap) / binWidth))].push_back(g);

    int bestBin = 0; size_t bestCount = 0;
    for (auto& kv : bins)
        if (kv.second.size() > bestCount) { bestCount = kv.second.size(); bestBin = kv.first; }

    std::vector<double> agreeing;
    for (int b = bestBin - 1; b <= bestBin + 1; ++b)
    {
        auto it = bins.find(b);
        if (it != bins.end()) agreeing.insert(agreeing.end(), it->second.begin(), it->second.end());
    }

    vote.spacing = medianOf(agreeing);
    vote.supportingVotes = static_cast<int>(agreeing.size());
    vote.agreement = static_cast<double>(vote.supportingVotes) / vote.totalVotes;
    return vote;
}

// How far row B's boundary pattern is shifted relative to row A, by
// trying every integer shift within half a key's width and keeping
// whichever lines up the most boundaries within noise tolerance.
double estimateRowShift(const std::vector<double>& fromX, const std::vector<double>& toXSorted, double spacing, const DetectionParams& params)
{
    if (fromX.empty() || toXSorted.empty() || spacing <= 0.0) return 0.0;

    const double tolerance = params.noiseConfidenceFactor * params.pixelNoiseStdDev;
    const int searchRadius = std::max(1, static_cast<int>(std::round(spacing / 2.0)));

    // Match COUNT alone under-determines the best shift: with a periodic
    // pattern, a shift a few pixels off from the true one can "self
    // match" every boundary against its own un-shifted neighbour right at
    // the tolerance edge, tying the true shift's match count exactly.
    // Breaking ties by the smaller total residual distance -- i.e.
    // preferring the shift that lines boundaries up more EXACTLY, not
    // just within tolerance -- resolves that ambiguity in favour of the
    // genuinely correct alignment.
    int bestShift = 0;
    int bestMatches = -1;
    double bestResidual = std::numeric_limits<double>::infinity();

    for (int shift = -searchRadius; shift <= searchRadius; ++shift)
    {
        int matches = 0;
        double residualSum = 0.0;

        for (double x : fromX)
        {
            double target = x + shift;
            auto it = std::lower_bound(toXSorted.begin(), toXSorted.end(), target);

            double bestLocalDist = std::numeric_limits<double>::infinity();
            if (it != toXSorted.end()) bestLocalDist = std::min(bestLocalDist, std::abs(*it - target));
            if (it != toXSorted.begin()) bestLocalDist = std::min(bestLocalDist, std::abs(*std::prev(it) - target));

            if (bestLocalDist <= tolerance) { ++matches; residualSum += bestLocalDist; }
        }

        if (matches > bestMatches || (matches == bestMatches && residualSum < bestResidual))
        {
            bestMatches = matches;
            bestResidual = residualSum;
            bestShift = shift;
        }
    }
    return bestMatches > 0 ? static_cast<double>(bestShift) : 0.0;
}

// ==================================================================
// 4. Pool rows into per-edge candidates with individual confidence
// ==================================================================
struct EdgeCandidate
{
    double xAtRef = 0.0; // position at the reference row height, after de-skewing tilt
    double width  = 0.0; // representative (median) run width
    int    supportingRows = 0;
    int    totalRows = 0;
    double confidence = 0.0;
};

struct EdgePool
{
    std::vector<EdgeCandidate> edges; // sorted by xAtRef
    double tiltSlope  = 0.0;
    double referenceY = 0.0;
    double spacing    = 0.0;
};

EdgePool poolEdgesAcrossRows(std::vector<RowEdgeScan> rows, int imageWidth, const DetectionParams& params)
{
    EdgePool pool;
    rows.erase(std::remove_if(rows.begin(), rows.end(), [](const RowEdgeScan& r) { return r.runs.empty(); }), rows.end());
    if (rows.empty()) return pool;

    std::sort(rows.begin(), rows.end(), [](const RowEdgeScan& a, const RowEdgeScan& b) { return a.y < b.y; });

    const double minGap = imageWidth * params.minGapFraction;
    const double maxGap = imageWidth * params.maxGapFraction;

    std::vector<double> allGaps;
    for (auto& row : rows)
    {
        std::vector<double> centers;
        for (auto& r : row.runs) centers.push_back(r.center);
        std::sort(centers.begin(), centers.end());
        for (size_t i = 1; i < centers.size(); ++i)
        {
            double d = centers[i] - centers[i - 1];
            if (d >= minGap && d <= maxGap) allGaps.push_back(d);
        }
    }

    SpacingVote vote = voteOnSpacing(allGaps, params);
    if (vote.spacing <= 0.0) return pool;
    pool.spacing = vote.spacing;

    // Tilt: accumulate row-to-row phase shift, robust-fit a line
    // through (y, cumulative offset).
    std::vector<std::pair<double, double>> offsetSamples;
    offsetSamples.emplace_back((double)rows.front().y, 0.0);
    double cumulative = 0.0;
    for (size_t i = 1; i < rows.size(); ++i)
    {
        std::vector<double> fromX, toX;
        for (auto& r : rows[i - 1].runs) fromX.push_back(r.center);
        for (auto& r : rows[i].runs) toX.push_back(r.center);
        std::sort(toX.begin(), toX.end());

        cumulative += estimateRowShift(fromX, toX, pool.spacing, params);
        offsetSamples.emplace_back((double)rows[i].y, cumulative);
    }
    LineFit tiltFit = fitLineRobust(offsetSamples, params);
    pool.tiltSlope = tiltFit.valid ? tiltFit.slope : 0.0;
    pool.referenceY = static_cast<double>(rows[rows.size() / 2].y);



    // De-skew every row's runs onto the reference height, then cluster.
    struct Sample { double x; double width; };
    std::vector<Sample> shifted;
    for (auto& row : rows)
        for (auto& r : row.runs)
            shifted.push_back({ r.center - pool.tiltSlope * (row.y - pool.referenceY), edgeRunWidth(r) });

    std::sort(shifted.begin(), shifted.end(), [](const Sample& a, const Sample& b) { return a.x < b.x; });


    const double mergeDistance = pool.spacing * 0.25;
    std::vector<std::vector<Sample>> clusters;
    for (auto& s : shifted)
    {
        if (!clusters.empty() && (s.x - clusters.back().back().x) < mergeDistance)
            clusters.back().push_back(s);
        else
            clusters.push_back({ s });
    }

    for (auto& cluster : clusters)
    {
        std::vector<double> xs, ws;
        for (auto& m : cluster) { xs.push_back(m.x); ws.push_back(m.width); }

        EdgeCandidate cand;
        cand.xAtRef = medianOf(xs);
        cand.width  = medianOf(ws);
        cand.supportingRows = static_cast<int>(cluster.size());
        cand.totalRows = static_cast<int>(rows.size());
        cand.confidence = static_cast<double>(cand.supportingRows) / cand.totalRows;
        pool.edges.push_back(cand);
    }


    // Fold in "do both neighboring gaps match the voted spacing" -- a
    // real key boundary should have consistent width on both sides;
    // an edge at an odd, unexplained spacing (a reflection, a crease)
    // is less trustworthy even if it showed up in a lot of rows.
    const double relTol = (params.noiseConfidenceFactor * std::sqrt(2.0) * params.pixelNoiseStdDev) / pool.spacing;
    for (size_t i = 0; i < pool.edges.size(); ++i)
    {
        bool leftOk = (i == 0) ||
            std::abs((pool.edges[i].xAtRef - pool.edges[i - 1].xAtRef) - pool.spacing) / pool.spacing <= relTol;
        bool rightOk = (i + 1 == pool.edges.size()) ||
            std::abs((pool.edges[i + 1].xAtRef - pool.edges[i].xAtRef) - pool.spacing) / pool.spacing <= relTol;

        double gapAgreement = (leftOk ? 0.5 : 0.0) + (rightOk ? 0.5 : 0.0);
        pool.edges[i].confidence = 0.5 * pool.edges[i].confidence + 0.5 * gapAgreement;
    }
    return pool;
}

int selectAnchorEdgeIndex(const EdgePool& pool, double imageWidth)
{
    // Confidence decides first; among edges tied (or effectively tied) on
    // confidence -- common on a very clean image, where many boundaries
    // are equally well supported -- prefer the one nearest the frame's
    // horizontal center, since that leaves the most room on both sides
    // for the two flanking white keys the next step needs to grow.
    int best = -1;
    double bestConf = -1.0;
    double bestCenterDist = std::numeric_limits<double>::infinity();
    const double center = imageWidth / 2.0;

    for (size_t i = 0; i < pool.edges.size(); ++i)
    {
        const double conf = pool.edges[i].confidence;
        const double centerDist = std::abs(pool.edges[i].xAtRef - center);

        if (conf > bestConf + 1e-9 || (std::abs(conf - bestConf) <= 1e-9 && centerDist < bestCenterDist))
        {
            bestConf = conf;
            bestCenterDist = centerDist;
            best = static_cast<int>(i);
        }
    }
    return best;
}

// ==================================================================
// 5. BFS region growing
//
// Both of the following are 4-connected BFS flood fills over pixels,
// starting from a seed believed to already be inside the target
// (an edge seam, or a key's interior). The difference between them is
// just what bounds the growth:
//   - an EDGE mask is bounded by a narrow perpendicular corridor around
//     the current best estimate of its own line -- this is what keeps
//     it from ever crossing into a black key's similarly dark surface,
//     which always sits farther away than that corridor is wide.
//   - a KEY mask is bounded by its two neighboring edges' lines (plus a
//     small margin) and by the coarse search band vertically -- this
//     is what keeps it from bleeding sideways into an adjacent key or
//     upward into a background that happens to share the keys' ivory
//     tone.
// Both also require colour similarity to accept a pixel, so a strong
// gradient alone is never enough on its own to keep growing.
// ==================================================================
struct EdgeMaskResult
{
    bool   valid = false;
    LineFit fit;       // x(y), refit from the grown mask's own pixels
    int    yMin = 0, yMax = 0;
    double medianWidth = 1.0;
    size_t pixelCount = 0;
};

EdgeMaskResult growEdgeMaskOnce(
    const cv::Mat& color,
    cv::Point seed,
    double slope,
    double intercept,
    double colorTolerance,
    int perpHalfWidth)
{
    EdgeMaskResult result;
    const int w = color.cols, h = color.rows;
    if (seed.x < 0 || seed.x >= w || seed.y < 0 || seed.y >= h) return result;

    const cv::Vec3b seedColor = color.at<cv::Vec3b>(seed.y, seed.x);
    auto colorClose = [&](const cv::Vec3b& c)
    {
        double db = (double)c[0] - seedColor[0], dg = (double)c[1] - seedColor[1], dr = (double)c[2] - seedColor[2];
        return std::sqrt(db * db + dg * dg + dr * dr) <= colorTolerance;
    };

    std::unordered_set<long long> visited;
    auto key = [w](int x, int y) { return (long long)y * w + x; };

    std::deque<cv::Point> frontier;
    frontier.push_back(seed);
    visited.insert(key(seed.x, seed.y));

    std::unordered_map<int, std::vector<int>> rowXs;
    rowXs[seed.y].push_back(seed.x);

    static const int dx[4] = { 0, 0, -1, 1 };
    static const int dy[4] = { -1, 1, 0, 0 };
    size_t pixelCount = 1;

    while (!frontier.empty())
    {
        cv::Point p = frontier.front(); frontier.pop_front();
        for (int d = 0; d < 4; ++d)
        {
            int nx = p.x + dx[d], ny = p.y + dy[d];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            long long k = key(nx, ny);
            if (visited.count(k)) continue;

            double predicted = slope * ny + intercept;
            if (std::abs(nx - predicted) > perpHalfWidth) continue; // too far sideways -- likely a different edge or a black key, not this one

            if (!colorClose(color.at<cv::Vec3b>(ny, nx))) continue;

            visited.insert(k);
            frontier.push_back({ nx, ny });
            rowXs[ny].push_back(nx);
            ++pixelCount;
        }
    }

    if (rowXs.size() < 3) return result;

    std::vector<std::pair<double, double>> centroids;
    std::vector<double> widths;
    int yMin = seed.y, yMax = seed.y;
    for (auto& kv : rowXs)
    {
        double mean = 0.0;
        for (int x : kv.second) mean += x;
        mean /= kv.second.size();
        centroids.emplace_back((double)kv.first, mean);

        auto minmax = std::minmax_element(kv.second.begin(), kv.second.end());
        widths.push_back(*minmax.second - *minmax.first + 1);
        yMin = std::min(yMin, kv.first);
        yMax = std::max(yMax, kv.first);
    }

    LineFit fit = leastSquaresFit(centroids); // growth was already constrained, no separate outlier pass needed
    result.valid = fit.valid;
    result.fit = fit;
    result.yMin = yMin; result.yMax = yMax;
    result.medianWidth = medianOf(widths);
    result.pixelCount = pixelCount;
    return result;
}

// Repeats the growth, re-centring the predicted line on the previous
// pass's own fit each time. This is what lets the mask keep growing
// along an edge whose true local tilt differs slightly from the
// initial, global row-voted estimate -- without ever widening
// perpHalfWidth, which is exactly what has to stay narrow to keep the
// mask off of a neighbouring black key.
EdgeMaskResult growEdgeMaskIterative(
    const cv::Mat& color,
    cv::Point seed,
    double initialSlope,
    double colorTolerance,
    int perpHalfWidth,
    int iterations)
{
    double slope = initialSlope;
    double intercept = seed.x - slope * seed.y;
    EdgeMaskResult best;

    for (int i = 0; i < std::max(1, iterations); ++i)
    {
        EdgeMaskResult r = growEdgeMaskOnce(color, seed, slope, intercept, colorTolerance, perpHalfWidth);
        if (!r.valid) break;
        best = r;
        slope = r.fit.slope;
        intercept = r.fit.intercept;
    }
    return best;
}

struct KeyRegionResult
{
    bool     valid = false;
    double   centerX = 0.0;   // median x of the grown mask
    cv::Vec3d meanColor{ 0, 0, 0 };
    int      yMin = 0, yMax = 0;
    size_t   pixelCount = 0;
};

// Flood-fills a key's interior, bounded in x by two already-known edge
// lines (so it can never bleed into a neighboring key or the seam
// itself) and in y by the coarse search band (so it can't climb into a
// background that happens to share the keys' ivory tone). Colour
// similarity is judged against the mask's OWN running mean rather than
// a fixed seed colour, tolerating a key's natural shading gradient
// while still rejecting a jump to a different surface entirely.
KeyRegionResult growKeyRegion(
    const cv::Mat& color,
    cv::Point seed,
    const LineFit& leftEdge,
    const LineFit& rightEdge,
    int yTopLimit,
    int yBottomLimit,
    double colorTolerance,
    int boundaryMarginPx)
{
    KeyRegionResult result;
    const int w = color.cols, h = color.rows;
    if (seed.x < 0 || seed.x >= w || seed.y < 0 || seed.y >= h) return result;

    cv::Vec3b seedColor = color.at<cv::Vec3b>(seed.y, seed.x);
    cv::Vec3d runningSum(seedColor[0], seedColor[1], seedColor[2]);
    size_t count = 1;

    auto colorClose = [&](const cv::Vec3b& c, const cv::Vec3d& ref)
    {
        double db = c[0] - ref[0], dg = c[1] - ref[1], dr = c[2] - ref[2];
        return std::sqrt(db * db + dg * dg + dr * dr) <= colorTolerance;
    };

    std::unordered_set<long long> visited;
    auto key = [w](int x, int y) { return (long long)y * w + x; };

    std::deque<cv::Point> frontier;
    frontier.push_back(seed);
    visited.insert(key(seed.x, seed.y));

    std::vector<int> allXs{ seed.x };
    int yMin = seed.y, yMax = seed.y;

    static const int dx[4] = { 0, 0, -1, 1 };
    static const int dy[4] = { -1, 1, 0, 0 };

    while (!frontier.empty())
    {
        cv::Point p = frontier.front(); frontier.pop_front();
        for (int d = 0; d < 4; ++d)
        {
            int nx = p.x + dx[d], ny = p.y + dy[d];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            if (ny < yTopLimit || ny > yBottomLimit) continue;
            long long k = key(nx, ny);
            if (visited.count(k)) continue;

            double lo = leftEdge.at(ny) + boundaryMarginPx;
            double hi = rightEdge.at(ny) - boundaryMarginPx;
            if (nx < lo || nx > hi) continue;

            cv::Vec3b c = color.at<cv::Vec3b>(ny, nx);
            cv::Vec3d runningMean = runningSum / (double)count;
            if (!colorClose(c, runningMean)) continue;

            visited.insert(k);
            frontier.push_back({ nx, ny });
            allXs.push_back(nx);
            runningSum += cv::Vec3d(c[0], c[1], c[2]);
            ++count;
            yMin = std::min(yMin, ny); yMax = std::max(yMax, ny);
        }
    }

    if (count < 8) return result; // too small a mask to trust

    std::sort(allXs.begin(), allXs.end());
    result.valid = true;
    result.centerX = allXs[allXs.size() / 2];
    result.meanColor = runningSum / (double)count;
    result.yMin = yMin; result.yMax = yMax;
    result.pixelCount = count;
    return result;
}

// ==================================================================
// 6. Black-key contrast detection (reused idea: local contrast against
// a wide neighborhood, run-length filtered to real black-key width)
// ==================================================================
std::vector<std::pair<int, int>> findRuns(int length, double minWidth, double maxWidth, const std::function<bool(int)>& predicate)
{
    std::vector<std::pair<int, int>> regions;
    bool inside = false;
    int start = 0;

    auto closeRegion = [&](int end)
    {
        int width = end - start + 1;
        if (width >= minWidth && width <= maxWidth) regions.emplace_back(start, end);
    };

    for (int x = 0; x < length; ++x)
    {
        bool active = predicate(x);
        if (active && !inside) { inside = true; start = x; }
        else if (!active && inside) { closeRegion(x - 1); inside = false; }
    }
    if (inside) closeRegion(length - 1);
    return regions;
}

std::vector<std::pair<int, int>> detectBlackKeyRegions(const cv::Mat& gray, int yStart, int yEnd, double keySpacing, const DetectionParams& params)
{
    const int w = gray.cols;
    if (keySpacing <= 0.0 || yEnd <= yStart) return {};

    auto brightness = brightnessProfile(gray, yStart, yEnd);
    auto smoothBrightness = slidingWindowAverage(brightness, std::max(1, static_cast<int>(std::round(keySpacing * 0.03))));

    const double expectedBlackKeyWidth = keySpacing * params.blackToWhiteKeyWidthRatio;
    int baselineRadius = std::max(3, static_cast<int>(std::round(expectedBlackKeyWidth / 2.0 + keySpacing * 0.5)));
    auto localMean = slidingWindowAverage(smoothBrightness, baselineRadius);

    std::vector<double> localContrast(w, 0.0);
    for (int x = 0; x < w; ++x) localContrast[x] = localMean[x] - smoothBrightness[x];

    double contrastThreshold = otsuThreshold(localContrast);
    const double blackKeyMinWidth = expectedBlackKeyWidth * (1.0 - params.blackKeyWidthToleranceFraction);
    const double blackKeyMaxWidth = expectedBlackKeyWidth * (1.0 + params.blackKeyWidthToleranceFraction);

    return findRuns(w, blackKeyMinWidth, blackKeyMaxWidth, [&](int x) { return localContrast[x] > contrastThreshold; });
}

bool gapHasBlackKey(const std::vector<std::pair<int, int>>& blackRegions, double gapLeftX, double gapRightX)
{
    for (auto& r : blackRegions)
    {
        double center = (r.first + r.second) / 2.0;
        if (center > gapLeftX && center < gapRightX) return true;
    }
    return false;
}

// ==================================================================
// 7. Pattern matching -- which of the 7 canonical white-key
// transitions does the anchor sit on?
// ==================================================================
struct PatternMatch { int rotation = 0; double score = 0.0; };

// flags[i] describes the transition that is (i - anchorIndexInFlags)
// steps to the right of the anchor's own transition.
PatternMatch matchOctavePattern(const std::vector<bool>& flags, int anchorIndexInFlags)
{
    PatternMatch best;
    best.score = -1.0;
    if (flags.empty()) { best.score = 0.0; return best; }

    for (int rotation = 0; rotation < 7; ++rotation)
    {
        int matches = 0;
        for (size_t i = 0; i < flags.size(); ++i)
        {
            int offset = static_cast<int>(i) - anchorIndexInFlags;
            int idx = ((rotation + offset) % 7 + 7) % 7;
            if (flags[i] == kOctaveBlackKeyPattern[idx]) ++matches;
        }
        double score = static_cast<double>(matches) / flags.size();
        if (score > best.score) best = { rotation, score };
    }
    return best;
}

// ==================================================================
// 8. Top-edge (contact line) tracing -- reused approach: colour
// distance walking -y from known key material until background
// stands out, snapped to the steepest point of the transition.
// ==================================================================
cv::Vec3d sampleColumnColor(const cv::Mat& colorFrame, int x, int yStart, int yEnd, int halfWidth)
{
    cv::Vec3d sum(0.0, 0.0, 0.0);
    int count = 0;
    const int xLo = std::max(0, x - halfWidth);
    const int xHi = std::min(colorFrame.cols - 1, x + halfWidth);
    yStart = std::max(0, yStart);
    yEnd = std::min(colorFrame.rows - 1, yEnd);

    for (int yy = yStart; yy <= yEnd; ++yy)
    {
        const cv::Vec3b* row = colorFrame.ptr<cv::Vec3b>(yy);
        for (int xx = xLo; xx <= xHi; ++xx) { sum[0] += row[xx][0]; sum[1] += row[xx][1]; sum[2] += row[xx][2]; ++count; }
    }
    return count == 0 ? sum : sum / static_cast<double>(count);
}

double colorDistance(const cv::Vec3d& a, const cv::Vec3d& b)
{
    double db = a[0] - b[0], dg = a[1] - b[1], dr = a[2] - b[2];
    return std::sqrt(db * db + dg * dg + dr * dr);
}

double sampleColumnDistance(const cv::Mat& colorFrame, int x, int y, int halfWidth, const cv::Vec3d& baselineColor)
{
    return colorDistance(sampleColumnColor(colorFrame, x, y, y, halfWidth), baselineColor);
}

int traceKeyTopEdge(
    const cv::Mat& colorFrame, int x, int insideY, int searchTopLimit, int halfWidth,
    const cv::Vec3d& baselineColor, int knownKeyRows, int minRunLength, const DetectionParams& params)
{
    searchTopLimit = std::max(0, searchTopLimit);
    insideY = std::min(insideY, colorFrame.rows - 1);
    if (insideY - searchTopLimit < minRunLength + 2) return -1;

    std::vector<double> distances;
    distances.reserve(insideY - searchTopLimit + 1);
    for (int y = insideY; y >= searchTopLimit; --y)
        distances.push_back(sampleColumnDistance(colorFrame, x, y, halfWidth, baselineColor));

    const double threshold = otsuThreshold(distances);
    const int keyRows = std::clamp(knownKeyRows, minRunLength, static_cast<int>(distances.size()));
    const std::vector<double> keySide(distances.begin(), distances.begin() + keyRows);

    const double keyMedian = medianOf(keySide);
    const double keySpread = kMadToStdDev * madOf(keySide, keyMedian);
    const double noiseFloor = keyMedian + params.noiseConfidenceFactor * std::max(keySpread, 1e-6);

    if (threshold <= noiseFloor) return -1;

    int run = 0;
    for (int i = 0; i < static_cast<int>(distances.size()); ++i)
    {
        if (distances[i] > threshold)
        {
            ++run;
            if (run >= minRunLength)
            {
                const int firstBackgroundIndex = i - run + 1;
                int bestIndex = firstBackgroundIndex;
                double bestGradient = -1.0;
                const int lo = std::max(1, firstBackgroundIndex - minRunLength);
                const int hi = std::min(static_cast<int>(distances.size()) - 2, firstBackgroundIndex + minRunLength);
                for (int j = lo; j <= hi; ++j)
                {
                    double gradient = distances[j + 1] - distances[j - 1];
                    if (gradient > bestGradient) { bestGradient = gradient; bestIndex = j; }
                }
                return insideY - bestIndex;
            }
        }
        else run = 0;
    }
    return -1;
}

bool findClearColumn(
    double centerX, int desiredHalfWidth, int minHalfWidth, double leftBound, double rightBound,
    const std::vector<std::pair<int, int>>& blackRegions, int& outX, int& outHalfWidth)
{
    double lo = std::max(leftBound, centerX - desiredHalfWidth);
    double hi = std::min(rightBound, centerX + desiredHalfWidth);

    for (auto& region : blackRegions)
    {
        if (region.second < lo || region.first > hi) continue;
        double leftSpace = region.first - 1 - lo;
        double rightSpace = hi - (region.second + 1);
        if (leftSpace >= rightSpace) hi = region.first - 1; else lo = region.second + 1;
    }

    if (hi <= lo) return false;
    const int loPx = static_cast<int>(std::ceil(lo));
    const int hiPx = static_cast<int>(std::floor(hi));
    if (hiPx < loPx) return false;

    const int availableHalfWidth = (hiPx - loPx) / 2;
    if (availableHalfWidth < minHalfWidth) return false;

    outHalfWidth = std::min(desiredHalfWidth, availableHalfWidth);
    outX = std::clamp(static_cast<int>(std::round(centerX)), loPx + outHalfWidth, hiPx - outHalfWidth);
    return true;
}

struct TraceColumn
{
    double    keyX = 0.0;
    int       sampleX = 0;
    int       halfWidth = 1;
    int       baselineY = 0;
    int       knownKeyRows = 1;
    cv::Vec3d baseline{ 0.0, 0.0, 0.0 };
};

std::vector<TraceColumn> buildWhiteTraceColumns(
    const std::vector<double>& whiteKeyCenters, const std::vector<std::pair<int, int>>& blackRegions,
    int regionYStart, int baselineY, int imageWidth, double keySpacing, const DetectionParams& params)
{
    std::vector<TraceColumn> columns;
    const int halfWidth = std::max(1, static_cast<int>(std::round(keySpacing * params.traceColumnHalfWidthFraction)));
    const int minHalfWidth = std::max(1, halfWidth / 2);

    for (size_t i = 0; i < whiteKeyCenters.size(); ++i)
    {
        const double centerX = whiteKeyCenters[i];
        const double leftBound = (i == 0) ? centerX - keySpacing / 2.0 : (whiteKeyCenters[i - 1] + centerX) / 2.0;
        const double rightBound = (i + 1 == whiteKeyCenters.size()) ? centerX + keySpacing / 2.0 : (centerX + whiteKeyCenters[i + 1]) / 2.0;

        TraceColumn column;
        column.keyX = centerX;
        column.baselineY = baselineY;
        column.knownKeyRows = std::max(1, baselineY - regionYStart);

        if (!findClearColumn(centerX, halfWidth, minHalfWidth, leftBound, rightBound, blackRegions, column.sampleX, column.halfWidth))
            continue;
        if (column.sampleX < 0 || column.sampleX >= imageWidth) continue;
        columns.push_back(column);
    }
    return columns;
}

std::vector<TraceColumn> buildBlackTraceColumns(
    const std::vector<std::pair<int, int>>& blackRegions, int regionYStart, int baselineY, int imageWidth, const DetectionParams& params)
{
    std::vector<TraceColumn> columns;
    for (auto& region : blackRegions)
    {
        const double centerX = (region.first + region.second) / 2.0;
        const int regionWidth = region.second - region.first + 1;
        const int halfWidth = std::max(1, static_cast<int>(std::floor(regionWidth * 0.5 * params.traceBlackColumnWidthFraction)));

        TraceColumn column;
        column.keyX = centerX;
        column.sampleX = static_cast<int>(std::round(centerX));
        column.halfWidth = halfWidth;
        column.baselineY = baselineY;
        column.knownKeyRows = std::max(1, baselineY - regionYStart);

        if (column.sampleX < 0 || column.sampleX >= imageWidth) continue;
        columns.push_back(column);
    }
    return columns;
}

void sampleBaselines(const cv::Mat& colorFrame, std::vector<TraceColumn>& columns, int patchRadius)
{
    for (auto& column : columns)
        column.baseline = sampleColumnColor(colorFrame, column.sampleX, column.baselineY - patchRadius, column.baselineY + patchRadius, column.halfWidth);
}

void rejectBaselineOutliers(std::vector<TraceColumn>& columns, const DetectionParams& params)
{
    if (columns.size() < 3) return;

    std::vector<double> blues, greens, reds;
    for (auto& c : columns) { blues.push_back(c.baseline[0]); greens.push_back(c.baseline[1]); reds.push_back(c.baseline[2]); }
    const cv::Vec3d medianColor(medianOf(blues), medianOf(greens), medianOf(reds));

    std::vector<double> deviations;
    for (auto& c : columns) deviations.push_back(colorDistance(c.baseline, medianColor));

    const double devMedian = medianOf(deviations);
    const double devSpread = kMadToStdDev * madOf(deviations, devMedian);
    const double cutoff = devMedian + params.noiseConfidenceFactor * std::max(devSpread, params.pixelNoiseStdDev);

    std::vector<TraceColumn> kept;
    for (size_t i = 0; i < columns.size(); ++i)
        if (deviations[i] <= cutoff) kept.push_back(columns[i]);
    if (kept.size() >= 2) columns = std::move(kept);
}

std::vector<std::pair<double, int>> traceColumns(
    const cv::Mat& colorFrame, const std::vector<TraceColumn>& columns, int searchHeight, int minRunLength, const DetectionParams& params)
{
    std::vector<std::pair<double, int>> best;
    if (columns.empty() || searchHeight <= 0) return best;

    const int attempts = std::max(1, params.traceSearchGrowthAttempts);
    for (int attempt = 0; attempt < attempts; ++attempt)
    {
        const int height = searchHeight * (attempt + 1);
        std::vector<std::pair<double, int>> samples;
        bool reachedFrameTop = true;

        for (auto& column : columns)
        {
            const int searchTopLimit = std::max(0, column.baselineY - height);
            if (searchTopLimit > 0) reachedFrameTop = false;

            const int edgeY = traceKeyTopEdge(colorFrame, column.sampleX, column.baselineY, searchTopLimit,
                column.halfWidth, column.baseline, column.knownKeyRows, minRunLength, params);
            if (edgeY >= 0) samples.emplace_back(column.keyX, edgeY);
        }

        if (samples.size() > best.size()) best = samples;
        const double successFraction = static_cast<double>(samples.size()) / columns.size();
        if (successFraction >= params.traceMinSuccessFraction || reachedFrameTop) break;
    }
    return best;
}

// ==================================================================
// 9. Keyboard result + orchestration
// ==================================================================
struct KeyInfo
{
    double x = 0.0;         // center column, at the pool's reference row height
    bool   confirmed = false; // true if measured/detected, false if purely copy-pasted from the pattern
    char   note = '?';        // white keys only: 'C'..'B'
};

struct Keyboard
{
    bool valid = false;

    double keySpacing = 0.0;
    double tiltSlope  = 0.0;
    double referenceY = 0.0;

    std::vector<KeyInfo> whiteKeys; // left-to-right
    std::vector<KeyInfo> blackKeys; // left-to-right

    LineFit contactLine; // y(x), the traced top edge
    int     yTop = 0;    // contactLine.at(width/2), for convenience
    int     yBottom = 0;

    double patternMatchScore = 0.0;
    double confidence = 0.0;
};

Keyboard detectKeyboard(const cv::Mat& frame, const DetectionParams& params)
{
    Keyboard kb;
    if (frame.empty()) return kb;

    cv::Mat gray = toGray(frame);
    cv::Mat color;
    if (frame.channels() == 3) color = frame; else cv::cvtColor(frame, color, cv::COLOR_GRAY2BGR);

    const int w = gray.cols, h = gray.rows;
    if (w < 100 || h < 100) return kb;

    const int searchTop = static_cast<int>(h * params.searchTopFraction);
    const int searchBottom = h - params.searchBottomMargin;
    if (searchBottom - searchTop < 10) return kb;

    // Rows used for spacing/tilt/edge voting are restricted to the band
    // BELOW where black keys end. A row scanned higher up sees both the
    // white-key gap edges AND each black key's own left/right edges --
    // real, strong contrast edges that are NOT white-key boundaries, and
    // whose spacing doesn't match the white-key spacing. Mixing them into
    // one vote biases the winning "spacing" toward whatever sub-interval
    // is most common between the two edge families, not the true key
    // width. The strip below the black keys has no such ambiguity: every
    // strong vertical edge there is a white-key seam. Black keys are
    // still detected from the upper strip separately (detectBlackKeyRegions),
    // just never allowed to feed the spacing/tilt vote.
    const int blackBandBottom = searchTop + static_cast<int>(std::round((searchBottom - searchTop) * params.blackKeyLengthRatio));
    int voteBandTop = blackBandBottom;
    if (searchBottom - voteBandTop < 20)
    {
        std::cerr << "White-only strip too short below the black-key band; voting over the full search band instead.\n";
        voteBandTop = searchTop;
    }

    const double roughSpacing = estimateRoughSpacing(gray, voteBandTop, searchBottom, params);
    if (roughSpacing <= 0.0) { std::cerr << "No usable periodicity in the search band.\n"; return kb; }

    // --- 1. Dense, independent, occlusion-tolerant row scan (white-only strip) ---
    auto rowYs = generateScanRowYs(voteBandTop, searchBottom, params);
    std::vector<RowEdgeScan> rows;
    for (int y : rowYs)
    {
        RowEdgeScan scan = scanRowForEdgesOcclusionTolerant(gray, y, roughSpacing, params);
        if ((int)scan.runs.size() >= params.minGapsPerRow + 1) rows.push_back(std::move(scan));
    }
    if (rows.empty()) { std::cerr << "Every scan row failed -- fully occluded, or not a keyboard.\n"; return kb; }

    // --- 2. Pool into per-edge candidates, vote spacing + tilt ---
    EdgePool pool = poolEdgesAcrossRows(std::move(rows), w, params);
    if (pool.edges.empty() || pool.spacing <= 0.0) { std::cerr << "Row voting produced no usable spacing.\n"; return kb; }

    int anchorIdx = selectAnchorEdgeIndex(pool, static_cast<double>(w));
    if (anchorIdx < 0) { std::cerr << "No confident anchor edge.\n"; return kb; }
    const EdgeCandidate anchor = pool.edges[anchorIdx];

    // --- 3. Refine the anchor edge with a colour/width-bounded BFS ---
    cv::Point anchorSeed(static_cast<int>(std::round(anchor.xAtRef)), static_cast<int>(std::round(pool.referenceY)));
    const int perpHalfWidth = std::max(1, static_cast<int>(std::round(pool.spacing / params.edgeBfsPerpHalfWidthDivisor)));
    EdgeMaskResult anchorMask = growEdgeMaskIterative(color, anchorSeed, pool.tiltSlope, params.edgeBfsColorTolerance, perpHalfWidth, params.edgeBfsRefineIterations);

    const double refinedSlope = anchorMask.valid ? anchorMask.fit.slope : pool.tiltSlope;

    auto edgeLineAt = [&](double xRef)
    {
        LineFit f; f.valid = true; f.slope = refinedSlope; f.intercept = xRef - refinedSlope * pool.referenceY;
        return f;
    };
    LineFit anchorEdgeFit = anchorMask.valid ? anchorMask.fit : edgeLineAt(anchor.xAtRef);

    // --- 4. Grow the two white keys bordering the anchor ---
    LineFit leftOuterEdge  = edgeLineAt(anchor.xAtRef - pool.spacing);
    LineFit rightOuterEdge = edgeLineAt(anchor.xAtRef + pool.spacing);

    cv::Point leftKeySeed(static_cast<int>(std::round((leftOuterEdge.at(pool.referenceY) + anchorEdgeFit.at(pool.referenceY)) / 2.0)), (int)pool.referenceY);
    cv::Point rightKeySeed(static_cast<int>(std::round((anchorEdgeFit.at(pool.referenceY) + rightOuterEdge.at(pool.referenceY)) / 2.0)), (int)pool.referenceY);

    KeyRegionResult leftKey  = growKeyRegion(color, leftKeySeed,  leftOuterEdge,  anchorEdgeFit, searchTop, searchBottom, params.keyBfsColorTolerance, params.keyBfsBoundaryMarginPx);
    KeyRegionResult rightKey = growKeyRegion(color, rightKeySeed, anchorEdgeFit, rightOuterEdge, searchTop, searchBottom, params.keyBfsColorTolerance, params.keyBfsBoundaryMarginPx);

    // --- 5. Black-key evidence around the anchor -> pattern rotation ---
    auto blackRegions = detectBlackKeyRegions(gray, searchTop, blackBandBottom, pool.spacing, params);

    std::vector<bool> flags;
    const int anchorFlagIndex = params.patternWindowRadius;
    for (int k = -params.patternWindowRadius; k <= params.patternWindowRadius; ++k)
    {
        double xLeft  = edgeLineAt(anchor.xAtRef + k * pool.spacing).at(pool.referenceY);
        double xRight = edgeLineAt(anchor.xAtRef + (k + 1) * pool.spacing).at(pool.referenceY);
        flags.push_back(gapHasBlackKey(blackRegions, xLeft, xRight));
    }
    PatternMatch patternMatch = matchOctavePattern(flags, anchorFlagIndex);
    kb.patternMatchScore = patternMatch.score;

    auto blackFlagFor = [&](int k) { return kOctaveBlackKeyPattern[((patternMatch.rotation + k) % 7 + 7) % 7]; };
    auto whiteNoteFor  = [&](int k) { return kOctaveWhiteNoteNames[((patternMatch.rotation + k) % 7 + 7) % 7]; };

    // --- 6. Copy-paste the layout across the whole frame width ---
    const int kMin = static_cast<int>(std::floor((0 - anchor.xAtRef) / pool.spacing)) - 1;
    const int kMax = static_cast<int>(std::ceil((w - anchor.xAtRef) / pool.spacing)) + 1;
    const double confirmTolerance = params.noiseConfidenceFactor * std::sqrt(2.0) * params.pixelNoiseStdDev;

    std::vector<double> edgeXs;
    std::vector<bool>   edgeConfirmed;
    for (int k = kMin; k <= kMax; ++k)
    {
        double xRef = anchor.xAtRef + k * pool.spacing;
        bool confirmed = false;
        for (auto& e : pool.edges)
            if (std::abs(e.xAtRef - xRef) <= confirmTolerance) { confirmed = true; break; }
        edgeXs.push_back(xRef);
        edgeConfirmed.push_back(confirmed);
    }

    for (size_t i = 0; i + 1 < edgeXs.size(); ++i)
    {
        const int k = kMin + static_cast<int>(i);
        const double centerX = (edgeXs[i] + edgeXs[i + 1]) / 2.0;
        if (centerX < 0 || centerX > w) continue;

        KeyInfo white;
        white.x = centerX;
        white.confirmed = edgeConfirmed[i] && edgeConfirmed[i + 1];
        white.note = whiteNoteFor(k);
        kb.whiteKeys.push_back(white);

        if (blackFlagFor(k))
        {
            double fallbackCenter = centerX;
            double bestCenter = fallbackCenter;
            bool found = false;
            for (auto& r : blackRegions)
            {
                double c = (r.first + r.second) / 2.0;
                if (c > edgeXs[i] && c < edgeXs[i + 1]) { bestCenter = c; found = true; break; }
            }
            KeyInfo black;
            black.x = bestCenter;
            black.confirmed = found;
            kb.blackKeys.push_back(black);
        }
    }

    // Splice the BFS-measured centers for the anchor's own two
    // flanking keys back into the generated layout.
    if (leftKey.valid)
    {
        int i = -1 - kMin;
        if (i >= 0 && i < (int)kb.whiteKeys.size()) kb.whiteKeys[i].x = leftKey.centerX;
    }
    if (rightKey.valid)
    {
        int i = 0 - kMin;
        if (i >= 0 && i < (int)kb.whiteKeys.size()) kb.whiteKeys[i].x = rightKey.centerX;
    }

    kb.keySpacing = pool.spacing;
    kb.tiltSlope = refinedSlope;
    kb.referenceY = pool.referenceY;
    kb.yBottom = searchBottom;

    // --- 7. Trace the true top edge from the generated key columns ---
    std::vector<double> whiteCentersForTrace;
    for (auto& k : kb.whiteKeys) whiteCentersForTrace.push_back(k.x);

    const int regionHeight = searchBottom - searchTop;
    const int whiteBaselineY = std::clamp(searchTop + (int)std::round(regionHeight * params.traceWhiteBaselineDepthFraction), searchTop, h - 1);
    const int blackBaselineY = std::clamp(searchTop + (int)std::round(regionHeight * params.blackKeyLengthRatio * params.traceBlackBaselineDepthFraction), searchTop, h - 1);
    const int patchRadius = std::max(1, (int)std::round(regionHeight * params.traceBaselinePatchFraction / 2.0));

    auto whiteColumns = buildWhiteTraceColumns(whiteCentersForTrace, blackRegions, searchTop, whiteBaselineY, w, pool.spacing, params);
    auto blackColumns = buildBlackTraceColumns(blackRegions, searchTop, blackBaselineY, w, params);

    sampleBaselines(color, whiteColumns, patchRadius);
    sampleBaselines(color, blackColumns, patchRadius);
    rejectBaselineOutliers(whiteColumns, params);
    rejectBaselineOutliers(blackColumns, params);

    const int minRunLength = std::max(2, (int)std::round(pool.spacing * params.traceMinRunFraction));
    const int searchHeight = std::max(1, (int)std::round(regionHeight * params.traceSearchHeightFraction));

    auto whiteSamples = traceColumns(color, whiteColumns, searchHeight, minRunLength, params);
    auto blackSamples = traceColumns(color, blackColumns, searchHeight, minRunLength, params);

    std::vector<std::pair<double, double>> asDoublePairs;
    for (auto& s : whiteSamples) asDoublePairs.emplace_back(s.first, (double)s.second);
    for (auto& s : blackSamples) asDoublePairs.emplace_back(s.first, (double)s.second);

    std::vector<std::pair<double, double>> ignoredInliers;
    kb.contactLine = fitLineRobustCapped(asDoublePairs, (double)w, (double)regionHeight, params, ignoredInliers);
    kb.yTop = kb.contactLine.valid ? (int)std::round(kb.contactLine.at(w / 2.0)) : searchTop;

    // --- 8. Confidence ---
    int confirmedWhite = 0; for (auto& k : kb.whiteKeys) if (k.confirmed) ++confirmedWhite;
    int confirmedBlack = 0; for (auto& k : kb.blackKeys) if (k.confirmed) ++confirmedBlack;
    double whiteConfirmRate = kb.whiteKeys.empty() ? 0.0 : (double)confirmedWhite / kb.whiteKeys.size();
    double blackConfirmRate = kb.blackKeys.empty() ? 0.0 : (double)confirmedBlack / kb.blackKeys.size();
    double flankScore = (leftKey.valid ? 0.5 : 0.0) + (rightKey.valid ? 0.5 : 0.0);

    kb.confidence = 0.30 * anchor.confidence + 0.20 * patternMatch.score + 0.10 * flankScore
                  + 0.25 * whiteConfirmRate + 0.15 * blackConfirmRate;
    kb.valid = !kb.whiteKeys.empty() && kb.confidence > 0.0;

    std::cout << "Anchor edge: x=" << anchor.xAtRef << " y=" << pool.referenceY << " confidence=" << anchor.confidence << "\n";
    std::cout << "Voted spacing: " << pool.spacing << " px, tilt: " << std::atan(refinedSlope) * 180.0 / kPi << " deg\n";
    std::cout << "Flanking key BFS: left=" << (leftKey.valid ? "ok" : "failed") << " right=" << (rightKey.valid ? "ok" : "failed") << "\n";
    std::cout << "Pattern match score: " << patternMatch.score << " (rotation " << patternMatch.rotation << ")\n";
    std::cout << "White keys: " << kb.whiteKeys.size() << " (" << confirmedWhite << " confirmed), "
              << "Black keys: " << kb.blackKeys.size() << " (" << confirmedBlack << " confirmed)\n";
    std::cout << "Overall confidence: " << kb.confidence << "\n";

    return kb;
}

// NOTE: no default argument here -- if keyboardDetection.h declares this
// with a default, the default belongs there only, and this overload
// should be deleted to avoid an ambiguous one-argument call.
Keyboard detectKeyboard(const cv::Mat& frame) { return detectKeyboard(frame, DetectionParams{}); }

Keyboard detectKeyboard(const std::vector<cv::Mat>& frames, const DetectionParams& params)
{
    return detectKeyboard(medianFrame(frames), params);
}
Keyboard detectKeyboard(const std::vector<cv::Mat>& frames) { return detectKeyboard(frames, DetectionParams{}); }

// ==================================================================
// 10. Retry loop + visualization
// ==================================================================
Keyboard calibrateFromVideo(cv::VideoCapture& cap, const DetectionParams& params = DetectionParams{})
{
    Keyboard best;
    cv::Mat frame;

    for (int attempt = 0; attempt < params.maxAttempts; ++attempt)
    {
        std::vector<cv::Mat> burst;
        for (int i = 0; i < params.burstSize && cap.read(frame); ++i) burst.push_back(frame.clone());
        if (burst.empty()) break;

        Keyboard candidate = detectKeyboard(burst, params);
        if (candidate.confidence > best.confidence) best = candidate;

        if (best.valid && best.confidence >= params.minAcceptableConfidence)
        {
            std::cout << "Accepted after " << (attempt + 1) << " attempt(s), confidence " << best.confidence << "\n";
            return best;
        }
    }

    if (best.valid)
        std::cerr << "Retry budget exhausted; returning best candidate (confidence " << best.confidence
                  << ", below the " << params.minAcceptableConfidence << " acceptance bar).\n";
    else
        std::cerr << "Retry budget exhausted without detecting a keyboard.\n";
    return best;
}

void visualizeKeyboard(cv::Mat frame, const Keyboard& kb)
{
    if (!kb.valid) { std::cerr << "No keyboard to visualize.\n"; return; }

    auto topAt = [&](double x) { return kb.contactLine.valid ? (int)std::round(kb.contactLine.at(x)) : kb.yTop; };

    for (auto& k : kb.whiteKeys)
        cv::line(frame, cv::Point((int)k.x, topAt(k.x)), cv::Point((int)k.x, kb.yBottom),
            k.confirmed ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 180, 0), k.confirmed ? 2 : 1);

    for (auto& k : kb.blackKeys)
        cv::line(frame, cv::Point((int)k.x, topAt(k.x)), cv::Point((int)k.x, kb.yBottom),
            k.confirmed ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 0, 160), k.confirmed ? 2 : 1);

    if (kb.contactLine.valid)
        cv::line(frame, cv::Point(0, topAt(0.0)), cv::Point(frame.cols, topAt(frame.cols)), cv::Scalar(255, 0, 255), 2);

    cv::imshow("Keyboard Calibration (v3)", frame);
    cv::waitKey(0);
}

} // namespace kbv3

#ifndef KBV3_NO_MAIN
int main(int argc, char** argv)
{
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) paths.emplace_back(argv[i]);
    if (paths.empty()) paths.emplace_back("frame.png");

    std::vector<cv::Mat> frames;
    for (auto& path : paths)
    {
        cv::Mat image = cv::imread(path);
        if (image.empty()) { std::cerr << "Could not open " << path << "\n"; return 1; }
        frames.push_back(std::move(image));
    }

    cv::Mat frame = kbv3::medianFrame(frames);
    if (frames.size() > 1) std::cout << "Calibrating from the temporal median of " << frames.size() << " frames\n";

    kbv3::Keyboard kb = kbv3::detectKeyboard(frame);
    if (!kb.valid) { std::cerr << "Could not determine keyboard geometry.\n"; return 1; }

    kbv3::visualizeKeyboard(frame, kb);
    return 0;
}
#endif