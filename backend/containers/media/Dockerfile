FROM public.ecr.aws/lambda/python:3.12

# System deps + static ffmpeg/ffprobe for serverless media & CV execution
RUN dnf install -y tar xz mesa-libGL glib2 && \
    curl -L -o /tmp/ffmpeg.tar.xz https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz && \
    mkdir -p /tmp/ffmpeg && \
    tar -xf /tmp/ffmpeg.tar.xz -C /tmp/ffmpeg --strip-components=1 && \
    cp /tmp/ffmpeg/ffmpeg /usr/local/bin/ffmpeg && \
    cp /tmp/ffmpeg/ffprobe /usr/local/bin/ffprobe && \
    chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe && \
    rm -rf /tmp/ffmpeg /tmp/ffmpeg.tar.xz && \
    dnf clean all

COPY pyproject.toml requirements.txt backend/containers/media/requirements-container.txt ${LAMBDA_TASK_ROOT}/
COPY backend ${LAMBDA_TASK_ROOT}/backend
COPY policies ${LAMBDA_TASK_ROOT}/policies
COPY demo ${LAMBDA_TASK_ROOT}/demo

RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements-container.txt

# Pre-bake faster-whisper tiny model (99 languages incl. EN, HI, TA, TE, KN, MR, GU, AS)
ENV WHISPER_CACHE_DIR=/opt/whisper_cache
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('tiny', device='cpu', compute_type='int8', download_root='/opt/whisper_cache')"

CMD ["backend.lambdas.media_processor.prepare_handler"]
