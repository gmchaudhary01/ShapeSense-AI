import React, { useCallback, useEffect, useState } from 'react';
import CustomCursor from './components/CustomCursor';
import PersistentHud from './components/PersistentHud';
import TitleStage from './components/TitleStage';
import SketchLabStage from './components/SketchLabStage';
import { checkFastAPIHealth, loadBrowserModel } from './lib/shapeEngine';

export default function App() {
  const [activeStage, setActiveStage] = useState('title'); // 'title' | 'lab'
  const [apiStatus, setApiStatus] = useState({ online: false });
  const [browserModelReady, setBrowserModelReady] = useState(false);
  const [browserMeta, setBrowserMeta] = useState(null);

  // Preload <2ms client-side Float32 MLP weights & probe FastAPI health
  useEffect(() => {
    let mounted = true;

    loadBrowserModel()
      .then((loaded) => {
        if (mounted) {
          setBrowserModelReady(true);
          setBrowserMeta(loaded.meta);
        }
      })
      .catch(() => {
        if (mounted) setBrowserModelReady(false);
      });

    const pollHealth = async () => {
      const status = await checkFastAPIHealth();
      if (mounted) setApiStatus(status);
    };

    pollHealth();
    const timer = setInterval(pollHealth, 12000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const handleApiConfirmed = useCallback((isOnline) => {
    setApiStatus((prev) => (prev.online === isOnline ? prev : { ...prev, online: isOnline }));
  }, []);

  return (
    <div className="viewport-coral-frame">
      <CustomCursor />

      <main className="artboard-shell">
        <PersistentHud
          activeStage={activeStage}
          onNavigate={setActiveStage}
        />

        <div className="stage-viewport">
          {activeStage === 'title' ? (
            <TitleStage onLaunchLab={() => setActiveStage('lab')} />
          ) : (
            <SketchLabStage
              apiStatus={apiStatus}
              onApiStatusConfirmed={handleApiConfirmed}
            />
          )}
        </div>
      </main>
    </div>
  );
}
