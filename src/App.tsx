import { useState, useRef, useCallback } from 'react';
import { pipeline, env } from '@huggingface/transformers';

// Разрешаем загрузку моделей из CDN
env.allowLocalModels = false;

type ImageItem = {
  id: string;
  file: File;
  url: string;
  description: string;
  descriptionRu: string;
  status: 'pending' | 'processing' | 'done' | 'error';
  error?: string;
};

type ProgressInfo = {
  status: string;
  progress: number;
  loaded: number;
  total: number;
};

type ModelStatus = 'idle' | 'loading-caption' | 'loading-translator' | 'ready' | 'error';

export default function App() {
  const [images, setImages] = useState<ImageItem[]>([]);
  const [modelStatus, setModelStatus] = useState<ModelStatus>('idle');
  const [modelProgress, setModelProgress] = useState<ProgressInfo | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [modelError, setModelError] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const captionerRef = useRef<any>(null);
  const translatorRef = useRef<any>(null);

  // Загрузка модели описания изображений
  const loadCaptionModel = useCallback(async () => {
    if (captionerRef.current) return;
    
    setModelStatus('loading-caption');
    setModelError('');

    try {
      const captioner = await pipeline('image-to-text', 'Xenova/vit-gpt2-image-captioning', {
        progress_callback: (progress: any) => {
          if (progress.status === 'progress') {
            setModelProgress({
              status: `📸 Модель описания: ${progress.name || 'Загрузка...'}`,
              progress: Math.round(progress.progress || 0),
              loaded: progress.loaded || 0,
              total: progress.total || 0,
            });
          } else if (progress.status === 'ready') {
            setModelProgress(null);
          }
        },
      });

      captionerRef.current = captioner;
    } catch (err: any) {
      console.error('Ошибка загрузки модели описания:', err);
      setModelStatus('error');
      setModelError(err.message || 'Не удалось загрузить модель описания');
      throw err;
    }
  }, []);

  // Загрузка модели перевода
  const loadTranslatorModel = useCallback(async () => {
    if (translatorRef.current) return;
    
    setModelStatus('loading-translator');
    setModelError('');

    try {
      const translator = await pipeline('translation', 'Xenova/opus-mt-en-ru', {
        progress_callback: (progress: any) => {
          if (progress.status === 'progress') {
            setModelProgress({
              status: `🌐 Модель перевода: ${progress.name || 'Загрузка...'}`,
              progress: Math.round(progress.progress || 0),
              loaded: progress.loaded || 0,
              total: progress.total || 0,
            });
          } else if (progress.status === 'ready') {
            setModelProgress(null);
          }
        },
      });

      translatorRef.current = translator;
    } catch (err: any) {
      console.error('Ошибка загрузки модели перевода:', err);
      setModelStatus('error');
      setModelError(err.message || 'Не удалось загрузить модель перевода');
      throw err;
    }
  }, []);

  // Загрузка всех моделей
  const loadAllModels = useCallback(async () => {
    if (captionerRef.current && translatorRef.current) return;
    
    try {
      if (!captionerRef.current) {
        await loadCaptionModel();
      }
      if (!translatorRef.current) {
        await loadTranslatorModel();
      }
      setModelStatus('ready');
    } catch (err: any) {
      setModelStatus('error');
      setModelError(err.message || 'Ошибка загрузки моделей');
    }
  }, [loadCaptionModel, loadTranslatorModel]);

  // Обработка файлов
  const handleFiles = useCallback((files: FileList | File[]) => {
    const imageFiles = Array.from(files).filter(f => f.type.startsWith('image/'));
    
    const newImages: ImageItem[] = imageFiles.map(file => ({
      id: crypto.randomUUID(),
      file,
      url: URL.createObjectURL(file),
      description: '',
      descriptionRu: '',
      status: 'pending',
    }));

    setImages(prev => [...prev, ...newImages]);
  }, []);

  // Drag & Drop
  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    handleFiles(e.dataTransfer.files);
  }, [handleFiles]);

  // Описание одного изображения
  const describeImage = async (item: ImageItem): Promise<{ en: string; ru: string }> => {
    if (!captionerRef.current || !translatorRef.current) {
      throw new Error('Модели не загружены');
    }

    // Читаем файл как ArrayBuffer
    const buffer = await item.file.arrayBuffer();
    
    // Генерируем описание на английском
    const captionResult = await captionerRef.current(buffer, {
      max_new_tokens: 100,
    });
    const englishText = captionResult[0]?.generated_text || 'Unable to describe';

    // Переводим на русский
    const translationResult = await translatorRef.current(englishText, {
      max_new_tokens: 200,
    });
    const russianText = translationResult[0]?.translation_text || 'Не удалось перевести';

    return { en: englishText, ru: russianText };
  };

  // Обработать все изображения
  const processAll = async () => {
    if (!captionerRef.current || !translatorRef.current) {
      await loadAllModels();
      if (!captionerRef.current || !translatorRef.current) return;
    }

    setIsProcessing(true);
    const pendingImages = images.filter(img => img.status === 'pending' || img.status === 'error');

    for (const img of pendingImages) {
      setImages(prev => prev.map(i => i.id === img.id ? { ...i, status: 'processing' } : i));
      
      try {
        const { en, ru } = await describeImage(img);
        setImages(prev => prev.map(i => i.id === img.id ? { 
          ...i, 
          description: en, 
          descriptionRu: ru,
          status: 'done' 
        } : i));
      } catch (err: any) {
        setImages(prev => prev.map(i => i.id === img.id ? { 
          ...i, 
          status: 'error', 
          error: err.message 
        } : i));
      }
    }

    setIsProcessing(false);
  };

  // Удалить изображение
  const removeImage = (id: string) => {
    setImages(prev => {
      const item = prev.find(i => i.id === id);
      if (item) URL.revokeObjectURL(item.url);
      return prev.filter(i => i.id !== id);
    });
  };

  // Очистить всё
  const clearAll = () => {
    images.forEach(img => URL.revokeObjectURL(img.url));
    setImages([]);
  };

  // Подсчёт
  const pendingCount = images.filter(i => i.status === 'pending' || i.status === 'error').length;
  const doneCount = images.filter(i => i.status === 'done').length;

  // Статус модели для отображения
  const getStatusLabel = () => {
    switch (modelStatus) {
      case 'idle':
        return { text: 'Модели не загружены', color: 'text-white/50', dot: 'bg-gray-500' };
      case 'loading-caption':
        return { text: 'Загрузка модели описания...', color: 'text-yellow-300', dot: 'bg-yellow-400 animate-pulse' };
      case 'loading-translator':
        return { text: 'Загрузка модели перевода...', color: 'text-yellow-300', dot: 'bg-yellow-400 animate-pulse' };
      case 'ready':
        return { text: 'Модели готовы', color: 'text-green-300', dot: 'bg-green-400' };
      case 'error':
        return { text: 'Ошибка загрузки', color: 'text-red-300', dot: 'bg-red-400' };
    }
  };

  const statusInfo = getStatusLabel();

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 text-white">
      {/* Header */}
      <header className="border-b border-white/10 backdrop-blur-sm bg-black/20">
        <div className="max-w-6xl mx-auto px-4 py-4 flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-purple-500 to-pink-500 flex items-center justify-center text-xl">
              🖼️
            </div>
            <div>
              <h1 className="text-xl font-bold bg-gradient-to-r from-purple-300 to-pink-300 bg-clip-text text-transparent">
                Image Describer
              </h1>
              <p className="text-xs text-white/50">AI-описание изображений на русском языке</p>
            </div>
          </div>
          
          {/* Статус модели */}
          <div className="flex items-center gap-2">
            <span className={`text-sm ${statusInfo.color} flex items-center gap-2`}>
              <span className={`w-2 h-2 rounded-full ${statusInfo.dot}`}></span>
              {statusInfo.text}
            </span>
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 py-8">
        {/* Прогресс загрузки моделей */}
        {(modelStatus === 'loading-caption' || modelStatus === 'loading-translator') && modelProgress && (
          <div className="mb-6 p-4 rounded-xl bg-white/5 border border-white/10 backdrop-blur-sm">
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm text-white/70">{modelProgress.status}</span>
              <span className="text-sm font-mono text-purple-300">{modelProgress.progress}%</span>
            </div>
            <div className="w-full h-2 bg-white/10 rounded-full overflow-hidden">
              <div 
                className="h-full bg-gradient-to-r from-purple-500 to-pink-500 rounded-full transition-all duration-300"
                style={{ width: `${modelProgress.progress}%` }}
              />
            </div>
            {modelProgress.total > 0 && (
              <p className="text-xs text-white/40 mt-1">
                {(modelProgress.loaded / 1024 / 1024).toFixed(1)} МБ / {(modelProgress.total / 1024 / 1024).toFixed(1)} МБ
              </p>
            )}
            <div className="mt-3 p-3 rounded-lg bg-blue-500/10 border border-blue-500/20">
              <p className="text-xs text-blue-200/70">
                💡 При первой загрузке модели скачиваются из интернета и кэшируются в браузере. 
                Повторные загрузки будут мгновенными.
              </p>
              <p className="text-xs text-blue-200/70 mt-1">
                📦 Модель описания (~250 МБ) + Модель перевода EN→RU (~30 МБ)
              </p>
            </div>
          </div>
        )}

        {/* Ошибка модели */}
        {modelStatus === 'error' && (
          <div className="mb-6 p-4 rounded-xl bg-red-500/10 border border-red-500/30">
            <p className="text-red-300 text-sm mb-2">❌ Ошибка загрузки моделей:</p>
            <p className="text-red-200/70 text-xs font-mono">{modelError}</p>
            <button 
              onClick={loadAllModels}
              className="mt-3 px-4 py-2 bg-red-500/20 hover:bg-red-500/30 border border-red-500/40 rounded-lg text-sm text-red-200 transition-colors"
            >
              Попробовать снова
            </button>
          </div>
        )}

        {/* Зона загрузки */}
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`
            relative rounded-2xl border-2 border-dashed p-12 text-center transition-all duration-300 mb-6
            ${dragOver 
              ? 'border-purple-400 bg-purple-500/10 scale-[1.02]' 
              : 'border-white/20 hover:border-white/40 hover:bg-white/5'
            }
          `}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => e.target.files && handleFiles(e.target.files)}
          />
          <input
            ref={folderInputRef}
            type="file"
            accept="image/*"
            multiple
            // @ts-ignore - webkitdirectory не в стандартных типах
            webkitdirectory=""
            directory=""
            className="hidden"
            onChange={(e) => e.target.files && handleFiles(e.target.files)}
          />
          
          <div className="text-5xl mb-4">📸</div>
          <p className="text-lg font-medium text-white/80 mb-4">
            Перетащите изображения или папку сюда
          </p>
          <div className="flex flex-wrap gap-3 justify-center">
            <button
              onClick={() => fileInputRef.current?.click()}
              className="px-5 py-2.5 rounded-lg bg-white/10 hover:bg-white/15 border border-white/20 text-sm text-white/80 transition-all hover:scale-105"
            >
              📄 Выбрать файлы
            </button>
            <button
              onClick={() => folderInputRef.current?.click()}
              className="px-5 py-2.5 rounded-lg bg-purple-500/20 hover:bg-purple-500/30 border border-purple-400/40 text-sm text-purple-200 transition-all hover:scale-105"
            >
              📁 Выбрать папку с изображениями
            </button>
          </div>
          <p className="text-sm text-white/40 mt-4">
            PNG, JPG, WEBP, GIF • Поддержка выбора целой папки
          </p>
        </div>

        {/* Кнопки действий */}
        {images.length > 0 && (
          <div className="flex items-center justify-between mb-6 flex-wrap gap-3">
            <div className="flex items-center gap-4 text-sm text-white/60">
              <span>📷 {images.length} изобр.</span>
              {doneCount > 0 && <span className="text-green-300">✓ {doneCount} описано</span>}
              {pendingCount > 0 && <span className="text-yellow-300">⏳ {pendingCount} ожидает</span>}
            </div>
            <div className="flex gap-3">
              <button
                onClick={clearAll}
                disabled={isProcessing}
                className="px-4 py-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-sm text-white/70 transition-colors disabled:opacity-50"
              >
                🗑️ Очистить
              </button>
              <button
                onClick={processAll}
                disabled={isProcessing || pendingCount === 0}
                className="px-6 py-2 rounded-lg bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-500 hover:to-pink-500 text-sm font-medium transition-all disabled:opacity-50 disabled:cursor-not-allowed shadow-lg shadow-purple-500/20"
              >
                {isProcessing ? (
                  <span className="flex items-center gap-2">
                    <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin"></span>
                    Обработка...
                  </span>
                ) : (
                  `✨ Описать ${pendingCount > 0 ? `(${pendingCount})` : ''}`
                )}
              </button>
            </div>
          </div>
        )}

        {/* Сетка изображений */}
        {images.length > 0 && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {images.map(img => (
              <div
                key={img.id}
                className="group rounded-xl overflow-hidden bg-white/5 border border-white/10 backdrop-blur-sm hover:border-white/20 transition-all"
              >
                {/* Превью */}
                <div className="relative aspect-video overflow-hidden bg-black/30">
                  <img
                    src={img.url}
                    alt={img.file.name}
                    className="w-full h-full object-cover"
                  />
                  
                  {/* Статус оверлей */}
                  {img.status === 'processing' && (
                    <div className="absolute inset-0 bg-black/60 flex items-center justify-center backdrop-blur-sm">
                      <div className="flex flex-col items-center gap-2">
                        <div className="w-8 h-8 border-3 border-purple-400/30 border-t-purple-400 rounded-full animate-spin"></div>
                        <span className="text-xs text-white/70">Анализ...</span>
                      </div>
                    </div>
                  )}

                  {/* Кнопка удаления */}
                  <button
                    onClick={(e) => { e.stopPropagation(); removeImage(img.id); }}
                    className="absolute top-2 right-2 w-7 h-7 rounded-full bg-black/60 hover:bg-red-500/80 flex items-center justify-center text-white/70 hover:text-white opacity-0 group-hover:opacity-100 transition-all text-sm"
                  >
                    ✕
                  </button>

                  {/* Бейдж статуса */}
                  {img.status === 'done' && (
                    <div className="absolute top-2 left-2 px-2 py-1 rounded-full bg-green-500/80 text-xs text-white font-medium">
                      ✓ Готово
                    </div>
                  )}
                </div>

                {/* Описание */}
                <div className="p-3">
                  <p className="text-xs text-white/40 truncate mb-2">{img.file.name}</p>
                  {img.status === 'pending' && (
                    <p className="text-sm text-white/30 italic">Ожидает описания...</p>
                  )}
                  {img.status === 'processing' && (
                    <p className="text-sm text-purple-300 animate-pulse">Генерирую описание...</p>
                  )}
                  {img.status === 'done' && (
                    <div className="space-y-2">
                      <div>
                        <p className="text-xs text-white/40 mb-0.5">🇷🇺 Русский:</p>
                        <p className="text-sm text-white/90 leading-relaxed">{img.descriptionRu}</p>
                      </div>
                      <details className="group/details">
                        <summary className="text-xs text-white/40 cursor-pointer hover:text-white/60 transition-colors">
                          🇬🇧 Оригинал (английский)
                        </summary>
                        <p className="text-xs text-white/50 mt-1 leading-relaxed">{img.description}</p>
                      </details>
                    </div>
                  )}
                  {img.status === 'error' && (
                    <p className="text-sm text-red-300">❌ {img.error || 'Ошибка'}</p>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Пустое состояние */}
        {images.length === 0 && (
          <div className="text-center py-12">
            <div className="inline-flex flex-col items-center gap-4 p-8 rounded-2xl bg-white/5 border border-white/10">
              <div className="flex gap-2 text-3xl">
                <span>🔒</span><span>🧠</span><span>🇷🇺</span>
              </div>
              <div className="space-y-2">
                <p className="text-white/70 font-medium">Полностью локально, на русском языке</p>
                <p className="text-sm text-white/40 max-w-md">
                  Все изображения обрабатываются прямо в вашем браузере. 
                  Описание генерируется на английском, затем переводится на русский. 
                  Данные никуда не отправляются.
                </p>
              </div>
              <div className="flex flex-wrap gap-2 justify-center mt-2">
                <span className="px-3 py-1 rounded-full bg-purple-500/20 text-purple-300 text-xs">Приватность</span>
                <span className="px-3 py-1 rounded-full bg-pink-500/20 text-pink-300 text-xs">Русский язык</span>
                <span className="px-3 py-1 rounded-full bg-blue-500/20 text-blue-300 text-xs">Выбор папки</span>
                <span className="px-3 py-1 rounded-full bg-green-500/20 text-green-300 text-xs">Без сервера</span>
              </div>
              <div className="mt-4 p-4 rounded-lg bg-white/5 border border-white/10 text-left max-w-md">
                <p className="text-xs text-white/50 font-medium mb-2">Как это работает:</p>
                <ol className="text-xs text-white/40 space-y-1 list-decimal list-inside">
                  <li>Загрузите изображения (файлы или целую папку)</li>
                  <li>Нажмите «Описать» — модели загрузятся автоматически</li>
                  <li>ViT-GPT2 генерирует описание на английском</li>
                  <li>Opus-MT переводит описание на русский</li>
                  <li>Всё происходит в вашем браузере!</li>
                </ol>
              </div>
            </div>
          </div>
        )}

        {/* Информация */}
        <footer className="mt-12 text-center text-xs text-white/30 space-y-1">
          <p>Модели: ViT-GPT2 (описание) + Opus-MT EN→RU (перевод) • Transformers.js + ONNX Runtime Web</p>
          <p>Все вычисления происходят в вашем браузере. Изображения не покидают ваше устройство.</p>
        </footer>
      </main>
    </div>
  );
}
