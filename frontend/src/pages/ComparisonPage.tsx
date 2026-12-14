import { useEffect, useState } from 'react';
import { isAxiosError } from 'axios';
import { BarChart3, GitCompareArrows, HardHat, ImageIcon, Users, Zap } from 'lucide-react';
import { ImageDropzone } from '../components/ImageDropzone';
import { compareModels } from '../services/api';
import type { ComparisonResponse, ModelBenchmarkResult, ModelType, NormalizedBox } from '../types';

const models: { key: ModelType; label: string; variant: string; tone: string }[] = [
  { key: 'yolov8n', label: 'YOLOv8n', variant: 'Nano', tone: 'bg-blue-50 text-blue-800' },
  { key: 'yolov8s', label: 'YOLOv8s', variant: 'Small', tone: 'bg-teal-50 text-teal-800' },
  { key: 'yolov5', label: 'YOLOv5', variant: 'Baseline', tone: 'bg-violet-50 text-violet-800' },
];
const imageSizes = [640, 800, 960];
const personThresholds = [0.15, 0.20, 0.25, 0.30, 0.35];
const metrics: { label: string; value: (result: ModelBenchmarkResult) => string | number }[] = [
  { label: 'Prediction time (one run)', value: (result) => result.inference_time_ms + ' ms' },
  { label: 'Person detections', value: ({ summary }) => summary.detected_people },
  { label: 'Helmet detections', value: ({ summary }) => summary.detected_helmets },
  { label: 'Workers inferred from vests', value: ({ summary }) => summary.inferred_workers },
  { label: 'Workers with enough evidence', value: ({ summary }) => summary.valid_evaluated },
  { label: 'Workers with a matched helmet', value: ({ summary }) => summary.helmet_ok },
  { label: 'Workers flagged for no helmet', value: ({ summary }) => summary.danger_no_helmet },
  { label: 'Workers with insufficient evidence', value: ({ summary }) => summary.insufficient_evidence },
  {
    label: 'Helmet compliance among evaluated workers',
    value: ({ summary }) => summary.valid_evaluated > 0
      ? summary.helmet_compliance_rate.toFixed(1) + '%'
      : 'Insufficient evidence',
  },
];

function boxStyle([x1, y1, x2, y2]: NormalizedBox, imageRatio: number) {
  const frameRatio = 4 / 3;
  const width = Math.min(1, imageRatio / frameRatio);
  const height = Math.min(1, frameRatio / imageRatio);
  return {
    left: ((1 - width) / 2 + x1 * width) * 100 + '%',
    top: ((1 - height) / 2 + y1 * height) * 100 + '%',
    width: (x2 - x1) * width * 100 + '%',
    height: (y2 - y1) * height * 100 + '%',
  };
}

export const ComparisonPage = () => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageSize, setImageSize] = useState(800);
  const [personThreshold, setPersonThreshold] = useState(0.35);
  const [isLoading, setIsLoading] = useState(false);
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null);
  const [selectedRegion, setSelectedRegion] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const disagreements = comparison?.disagreements ?? [];
  const activeRegion = selectedRegion === null ? undefined : disagreements[selectedRegion];

  useEffect(() => {
    if (previewUrl) return () => URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  const selectFile = (file: File | null) => {
    if (isLoading) return;
    setSelectedFile(file);
    setPreviewUrl(file ? URL.createObjectURL(file) : null);
    setComparison(null);
    setSelectedRegion(null);
    setError(null);
  };

  const runComparison = async () => {
    if (!selectedFile || isLoading) return;
    setIsLoading(true);
    setComparison(null);
    setSelectedRegion(null);
    setError(null);

    try {
      setComparison(await compareModels(selectedFile, 0.25, personThreshold, 0.45, imageSize));
    } catch (failure) {
      const detail = isAxiosError<{ detail?: unknown }>(failure) ? failure.response?.data.detail : undefined;
      setError(typeof detail === 'string' ? detail : 'Could not run the comparison. Try again.');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex flex-col gap-6">
      <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        <header className="bg-gradient-to-r from-slate-950 via-slate-900 to-teal-900 px-5 py-6 text-white sm:px-7">
          <div className="flex items-center gap-4">
            <div className="shrink-0 rounded-xl bg-teal-400/15 p-3 text-teal-200">
              <GitCompareArrows aria-hidden="true" className="h-6 w-6" />
            </div>
            <div>
              <h2 className="text-xl font-bold tracking-tight sm:text-2xl">Compare PPE models</h2>
              <p className="mt-1 text-sm text-slate-200">Three models, one image, shared settings.</p>
            </div>
          </div>
        </header>
        <div className="grid items-center gap-6 p-5 sm:p-7 md:grid-cols-[1.7fr_1fr]">
          <ImageDropzone
            selectedFile={selectedFile}
            previewUrl={previewUrl}
            onFileSelect={selectFile}
            onClear={() => selectFile(null)}
            accentColor="teal"
            label="Select an image to compare"
          />
          <div className="grid gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 sm:grid-cols-2">
            <label className="text-xs font-semibold text-slate-700">
              Inference size
              <select
                className="mt-1 block w-full rounded-lg border border-slate-300 bg-white p-2 text-sm"
                disabled={isLoading}
                value={imageSize}
                onChange={(event) => setImageSize(Number(event.target.value))}
              >
                {imageSizes.map((size) => <option key={size} value={size}>{size} px</option>)}
              </select>
            </label>
            <label className="text-xs font-semibold text-slate-700">
              Person confidence
              <select
                className="mt-1 block w-full rounded-lg border border-slate-300 bg-white p-2 text-sm"
                disabled={isLoading}
                value={personThreshold}
                onChange={(event) => setPersonThreshold(Number(event.target.value))}
              >
                {personThresholds.map((threshold) => <option key={threshold} value={threshold}>{threshold.toFixed(2)}</option>)}
              </select>
            </label>
            <p className="text-xs text-slate-600 sm:col-span-2">PPE confidence 0.25 · NMS IoU 0.45</p>
            <button
              type="button"
              onClick={runComparison}
              disabled={!selectedFile || isLoading}
              className="flex items-center justify-center gap-2 rounded-xl bg-teal-700 p-3 text-sm font-bold text-white hover:bg-teal-800 disabled:bg-slate-400 sm:col-span-2"
            >
              {isLoading ? (
                <span className="h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent" />
              ) : (
                <Zap className="h-4 w-4" />
              )}
              {isLoading ? 'Running models…' : 'Compare models'}
            </button>
          </div>
        </div>
        {error && <p role="alert" className="mx-5 mb-5 text-sm text-rose-700 sm:mx-7">{error}</p>}
      </section>

      {comparison && (
        <>
          <section aria-labelledby="visual-results">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 id="visual-results" className="flex items-center gap-2 font-bold text-slate-900">
                <ImageIcon aria-hidden="true" className="h-4 w-4 text-teal-700" /> Results for this image
              </h3>
              <p className="rounded-lg bg-slate-100 px-3 py-1.5 text-xs text-slate-700">
                {comparison.settings.imgsz} px · Person {comparison.settings.conf_person.toFixed(2)}
                {' · PPE '}{comparison.settings.conf_ppe.toFixed(2)}
                {' · NMS IoU '}{comparison.settings.iou_threshold.toFixed(2)}
              </p>
            </div>
            <aside className="mb-4 rounded-xl border border-slate-200 bg-white p-4">
              <h4 className="text-sm font-bold text-slate-900">Where models disagree</h4>
              {disagreements.length > 0 ? (
                <>
                  <p className="mt-1 text-xs text-slate-600">
                    Select a region to see matching boxes in teal, missing matches in dashed amber, and linked helmets in blue.
                  </p>
                  <div className="mt-3 flex max-h-28 flex-wrap gap-2 overflow-y-auto p-1" role="group" aria-label="Disagreement regions">
                    {disagreements.map((region, index) => (
                      <button
                        key={index}
                        type="button"
                        aria-pressed={selectedRegion === index}
                        onClick={() => setSelectedRegion(selectedRegion === index ? null : index)}
                        className="rounded-lg border border-slate-200 px-3 py-1.5 text-left text-xs font-medium text-slate-700 hover:bg-slate-50 aria-pressed:border-teal-700 aria-pressed:bg-teal-50 aria-pressed:text-teal-900"
                      >
                        {region.class_name === 'person' ? 'Person' : 'Helmet'} {index + 1}
                        {region.helmet_match_differs ? ' · Helmet link differs' : ' · Detection differs'}
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <p className="mt-1 text-xs text-slate-600">
                  {Object.keys(comparison.results).length < 2
                    ? 'At least two model results are needed.'
                    : 'No person or helmet disagreements found.'}
                </p>
              )}
            </aside>
            <div className="grid gap-4 md:grid-cols-3">
            {models.map(({ key, label, variant, tone }) => {
              const result = comparison.results[key];
              const detection = activeRegion?.detections[key];
              return (
                <article className="min-w-0 overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm" key={key}>
                  <header className={tone + ' flex items-center justify-between gap-2 px-4 py-3'}>
                    <h4 className="text-sm font-bold">{label}</h4>
                    <span className="text-xs font-medium">{variant}</span>
                  </header>
                  {result ? (
                    <>
                      <div className="relative bg-slate-950">
                        <img src={result.image_base64} alt={label + ' detections and worker assessments'} className="aspect-[4/3] w-full object-contain" />
                        {activeRegion && (
                          <span
                            aria-hidden="true"
                            className={'pointer-events-none absolute border-2 shadow-[0_0_0_1px_#0f172a] ' + (
                              detection ? 'border-teal-300' : 'border-dashed border-amber-300'
                            )}
                            style={boxStyle(detection?.bbox ?? activeRegion.bbox, comparison.image_aspect_ratio)}
                          />
                        )}
                        {activeRegion?.helmet_match_differs && detection?.matched_helmet_bbox && (
                          <span
                            aria-hidden="true"
                            className="pointer-events-none absolute border-2 border-sky-400 shadow-[0_0_0_1px_#0f172a]"
                            style={boxStyle(detection.matched_helmet_bbox, comparison.image_aspect_ratio)}
                          />
                        )}
                      </div>
                      {activeRegion && (
                        <p className={'px-4 py-2 text-xs font-medium ' + (detection ? 'bg-teal-50 text-teal-900' : 'bg-amber-50 text-amber-900')}>
                          {detection ? 'Matching detection' : 'No matching detection'}
                          {activeRegion.helmet_match_differs && detection && (
                            detection.matched_helmet_bbox ? ' · Helmet linked' : ' · No helmet linked'
                          )}
                        </p>
                      )}
                      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 pt-3 text-xs font-semibold text-slate-700">
                        <span className="flex items-center gap-1.5"><Users aria-hidden="true" className="h-4 w-4 text-teal-700" />{result.summary.detected_people} people</span>
                        <span className="flex items-center gap-1.5"><HardHat aria-hidden="true" className="h-4 w-4 text-teal-700" />{result.summary.detected_helmets} helmets</span>
                      </div>
                      <p className="break-all px-4 pb-4 pt-2 text-xs text-slate-600">
                        {(result.parameter_count / 1_000_000).toFixed(2)}M parameters
                        <span className="mt-1 block font-mono">{result.checkpoint}</span>
                      </p>
                    </>
                  ) : (
                    <p className="p-4 text-sm text-rose-700">{comparison.errors[key] ?? 'Result unavailable.'}</p>
                  )}
                </article>
              );
            })}
            </div>
          </section>

          <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
            <div className="border-b border-slate-200 p-5">
              <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900">
                <BarChart3 aria-hidden="true" className="h-4 w-4 text-teal-700" /> Comparison details
              </h3>
              <p className="mt-1 text-xs text-slate-600">Use labeled test images to measure precision and recall. Repeat runs to compare typical latency.</p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[480px] text-left text-xs">
                <thead className="bg-slate-50 text-slate-700">
                  <tr>
                    <th scope="col" className="px-5 py-3">Metric</th>
                    {models.map(({ key, label, tone }) => <th scope="col" className={tone + ' px-4 py-3'} key={key}>{label}</th>)}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {metrics.map(({ label, value }) => (
                    <tr className="even:bg-slate-50/60" key={label}>
                      <th scope="row" className="px-5 py-3 font-medium text-slate-700">{label}</th>
                      {models.map(({ key }) => {
                        const result = comparison.results[key];
                        return <td className="px-4 py-3 tabular-nums" key={key}>{result ? value(result) : '—'}</td>;
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
