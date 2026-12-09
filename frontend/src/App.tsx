import { useEffect, useRef, useState } from "react";
import { apiClient } from "./api/client";
import { CommandPalette } from "./components/CommandPalette";
import { Layout } from "./components/Layout";
import { ToastProvider, useToast } from "./components/ToastProvider";
import { ExperimentalModelsPage } from "./pages/ExperimentalModelsPage";
import { FieldMonitoringPage } from "./pages/FieldMonitoringPage";
import { NewAnalysisWorkflowPage } from "./pages/NewAnalysisWorkflowPage";
import { OverviewPage } from "./pages/OverviewPage";
import { SampleAnalysisPage } from "./pages/SampleAnalysisPage";
import { SegmentationComparisonPage } from "./pages/SegmentationComparisonPage";
import { SpectralExplorerPage } from "./pages/SpectralExplorerPage";
import { VegetationHealthPage } from "./pages/VegetationHealthPage";
import type {
  IndexScope,
  NavPageId,
  SampleIndicesResponse,
  SampleMetadataResponse,
  SampleSegmentationResponse,
  SamplesListResponse,
  SampleVisualizationsResponse,
  UavFlightAnalysisResponse,
  UavFlightsListResponse,
} from "./types/api";

function WorkspaceShell() {
  const { pushToast } = useToast();
  const [activePage, setActivePage] = useState<NavPageId>("new_analysis");
  const [paletteOpen, setPaletteOpen] = useState<boolean>(false);

  const [samplesCatalog, setSamplesCatalog] = useState<SamplesListResponse | null>(null);
  const [selectedSampleId, setSelectedSampleId] = useState<string>("Fdga1");
  const [toleranceNm, setToleranceNm] = useState<number>(20.0);
  const [saviL, setSaviL] = useState<number>(0.5);
  const [indexScope, setIndexScope] = useState<IndexScope>("inclusive_leaf");

  const [uavCatalog, setUavCatalog] = useState<UavFlightsListResponse | null>(null);
  const [selectedFlightId, setSelectedFlightId] = useState<string>("");
  const [uavAnalysis, setUavAnalysis] = useState<UavFlightAnalysisResponse | null>(null);
  const [loadingUav, setLoadingUav] = useState<boolean>(false);
  const [uavError, setUavError] = useState<string | null>(null);

  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [metadata, setMetadata] = useState<SampleMetadataResponse | null>(null);
  const [visualizations, setVisualizations] = useState<SampleVisualizationsResponse | null>(null);
  const [segmentation, setSegmentation] = useState<SampleSegmentationResponse | null>(null);
  const [indicesData, setIndicesData] = useState<SampleIndicesResponse | null>(null);

  const [loadingSample, setLoadingSample] = useState<boolean>(false);
  const [sampleError, setSampleError] = useState<string | null>(null);

  const [loadingIndices, setLoadingIndices] = useState<boolean>(false);
  const [indicesError, setIndicesError] = useState<string | null>(null);

  const loadedSampleKeyRef = useRef<string | null>(null);
  const loadedIndicesKeyRef = useRef<string | null>(null);
  const loadedUavKeyRef = useRef<string | null>(null);

  // Global Cmd+K / Ctrl+K shortcut for Command Palette
  useEffect(() => {
    const handleGlobalKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((open) => !open);
      }
    };
    window.addEventListener("keydown", handleGlobalKey);
    return () => window.removeEventListener("keydown", handleGlobalKey);
  }, []);

  // Load Grapevine & UAV catalogs on mount
  useEffect(() => {
    let active = true;
    apiClient
      .getSamples()
      .then((res) => {
        if (!active) return;
        setSamplesCatalog(res);
        setCatalogError(null);
        if (res.samples.length > 0) {
          const firstAvail = res.samples.find((s) => s.available_locally)?.sample_id ?? res.samples[0].sample_id;
          setSelectedSampleId((prev) => (res.samples.some((s) => s.sample_id === prev) ? prev : firstAvail));
        }
      })
      .catch((err) => {
        if (!active) return;
        const msg =
          err instanceof Error ? err.message : "Cannot reach FastAPI backend on http://127.0.0.1:8000.";
        setCatalogError(msg);
        pushToast("error", "Backend API Connection Issue", msg);
      });

    apiClient
      .getUavFlights()
      .then((res) => {
        if (!active) return;
        setUavCatalog(res);
        if (res.flights.length > 0) {
          setSelectedFlightId((prev) => (res.flights.some((f) => f.flight_id === prev) ? prev : res.flights[0].flight_id));
        }
      })
      .catch(() => {
        // Handled cleanly inside FieldMonitoringPage if user opens UAV tab
      });

    return () => {
      active = false;
    };
  }, [pushToast]);

  // Load Grapevine leaf analysis when Research Explorer leaf tabs are active
  useEffect(() => {
    if (
      activePage === "new_analysis" ||
      activePage === "experimental" ||
      activePage === "overview" ||
      activePage === "vegetation" ||
      activePage === "field"
    ) {
      return;
    }
    const reqKey = `${selectedSampleId}:${toleranceNm.toFixed(1)}`;
    if (loadedSampleKeyRef.current === reqKey && metadata && visualizations && segmentation) {
      return;
    }

    let active = true;
    setLoadingSample(true);
    setSampleError(null);

    Promise.all([
      apiClient.getSampleMetadata(selectedSampleId),
      apiClient.getSampleVisualizations(selectedSampleId, toleranceNm),
      apiClient.getSampleSegmentation(selectedSampleId, toleranceNm),
    ])
      .then(([metaRes, visRes, segRes]) => {
        if (!active) return;
        setMetadata(metaRes);
        setVisualizations(visRes);
        setSegmentation(segRes);
        loadedSampleKeyRef.current = reqKey;
      })
      .catch((err) => {
        if (!active) return;
        loadedSampleKeyRef.current = null;
        const msg = err instanceof Error ? err.message : "Failed to load sample cube.";
        setSampleError(msg);
        pushToast("error", `Failed to load ${selectedSampleId}`, msg);
      })
      .finally(() => {
        if (active) setLoadingSample(false);
      });

    return () => {
      active = false;
    };
  }, [activePage, selectedSampleId, toleranceNm, metadata, visualizations, segmentation, pushToast]);

  // Load Grapevine vegetation indices
  useEffect(() => {
    if (activePage !== "vegetation") return;
    const idxKey = `${selectedSampleId}:${indexScope}:${toleranceNm.toFixed(1)}:${saviL.toFixed(2)}`;
    if (loadedIndicesKeyRef.current === idxKey && indicesData) {
      return;
    }

    let active = true;
    setLoadingIndices(true);
    setIndicesError(null);

    apiClient
      .getSampleIndices(selectedSampleId, indexScope, toleranceNm, saviL)
      .then((res) => {
        if (!active) return;
        setIndicesData(res);
        loadedIndicesKeyRef.current = idxKey;
      })
      .catch((err) => {
        if (!active) return;
        loadedIndicesKeyRef.current = null;
        const msg = err instanceof Error ? err.message : "Failed to compute vegetation indices.";
        setIndicesError(msg);
        pushToast("error", "Vegetation Index Computation Failed", msg);
      })
      .finally(() => {
        if (active) setLoadingIndices(false);
      });

    return () => {
      active = false;
    };
  }, [activePage, selectedSampleId, indexScope, toleranceNm, saviL, indicesData, pushToast]);

  // Load UAV field monitoring analysis when Field Monitoring page is active
  useEffect(() => {
    if (activePage !== "field" || !selectedFlightId) return;
    const uKey = `${selectedFlightId}:${toleranceNm.toFixed(1)}`;
    if (loadedUavKeyRef.current === uKey && uavAnalysis) {
      return;
    }

    let active = true;
    setLoadingUav(true);
    setUavError(null);

    apiClient
      .getUavFlightAnalysis(selectedFlightId, toleranceNm)
      .then((res) => {
        if (!active) return;
        setUavAnalysis(res);
        loadedUavKeyRef.current = uKey;
      })
      .catch((err) => {
        if (!active) return;
        loadedUavKeyRef.current = null;
        const msg = err instanceof Error ? err.message : "Failed to load UAV flight strip analysis.";
        setUavError(msg);
        pushToast("error", "UAV Swath Loading Failed", msg);
      })
      .finally(() => {
        if (active) setLoadingUav(false);
      });

    return () => {
      active = false;
    };
  }, [activePage, selectedFlightId, toleranceNm, uavAnalysis, pushToast]);

  return (
    <>
      <Layout
        activePage={activePage}
        onNavigate={setActivePage}
        samplesCatalog={samplesCatalog}
        selectedSampleId={selectedSampleId}
        onSelectSample={setSelectedSampleId}
        uavCatalog={uavCatalog}
        selectedFlightId={selectedFlightId}
        onSelectFlight={setSelectedFlightId}
        toleranceNm={toleranceNm}
        onChangeToleranceNm={setToleranceNm}
        saviL={saviL}
        onChangeSaviL={setSaviL}
        onOpenCommandPalette={() => setPaletteOpen(true)}
      >
        {catalogError && (
          <div className="mb-7 rounded-2xl border border-red-300 bg-red-50 p-6 text-[16px] text-red-950 shadow-xs">
            <div className="font-bold text-[19px]">Backend API Connection Issue</div>
            <p className="mt-1.5 leading-relaxed">
              {catalogError} Ensure the FastAPI server is running on{" "}
              <code className="bg-red-100 px-2 py-0.5 rounded font-mono text-[14px]">http://127.0.0.1:8000</code> using{" "}
              <code className="bg-red-100 px-2 py-0.5 rounded font-mono text-[14px]">
                python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
              </code>
              .
            </p>
          </div>
        )}

        {activePage === "new_analysis" && (
          <NewAnalysisWorkflowPage
            samplesCatalog={samplesCatalog}
            selectedSampleId={selectedSampleId}
            onSelectSample={setSelectedSampleId}
            uavCatalog={uavCatalog}
            selectedFlightId={selectedFlightId}
            onSelectFlight={setSelectedFlightId}
          />
        )}

        {activePage === "experimental" && <ExperimentalModelsPage />}

        {activePage === "overview" && (
          <OverviewPage
            samplesCatalog={samplesCatalog}
            selectedSampleId={selectedSampleId}
            onSelectSample={setSelectedSampleId}
            onNavigate={setActivePage}
          />
        )}

        {activePage === "analysis" && (
          <SampleAnalysisPage
            metadata={metadata}
            visualizations={visualizations}
            loading={loadingSample}
            error={sampleError}
          />
        )}

        {activePage === "vegetation" && (
          <VegetationHealthPage
            indicesData={indicesData}
            scope={indexScope}
            onChangeScope={setIndexScope}
            loading={loadingIndices}
            error={indicesError}
          />
        )}

        {activePage === "spectral" && (
          <SpectralExplorerPage
            sampleId={selectedSampleId}
            visualizations={visualizations}
            loadingVis={loadingSample}
            visError={sampleError}
          />
        )}

        {activePage === "segmentation" && (
          <SegmentationComparisonPage
            segmentation={segmentation}
            visualizations={visualizations}
            loading={loadingSample}
            error={sampleError}
          />
        )}

        {activePage === "field" && (
          <FieldMonitoringPage
            uavCatalog={uavCatalog}
            selectedFlightId={selectedFlightId}
            analysis={uavAnalysis}
            loading={loadingUav}
            error={uavError}
          />
        )}
      </Layout>

      <CommandPalette
        isOpen={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        activePage={activePage}
        onNavigate={setActivePage}
        samples={samplesCatalog?.samples ?? []}
        onSelectSample={setSelectedSampleId}
        uavFlights={uavCatalog?.flights ?? []}
        onSelectFlight={setSelectedFlightId}
      />
    </>
  );
}

export function App() {
  return (
    <ToastProvider>
      <WorkspaceShell />
    </ToastProvider>
  );
}

export default App;
