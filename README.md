# YouTube Toolkit

A YouTube CLI for agents: search videos, fetch their metadata, transcripts, comments, and curated screenshots, and download them, their sound, or their frames. It is modular: the core needs no keys, and screenshots, speech-to-text, embeddings, a decision model, and an LLM each switch on once you install or set them up, with a provider you choose or, for embeddings and speech-to-text, a local model.

![The toolkit as an editing timeline of one video: search and channel find a video, and each flag of the video command is a track along it, the plain tracks needing no key and the coloured ones switched on by a model.](docs/architecture.svg)

## Install

On macOS, run in Terminal:

```bash
curl -LsSf https://raw.githubusercontent.com/teron131/youtube-toolkit/main/install.sh | sh
```

On Windows, run in PowerShell:

```powershell
irm https://raw.githubusercontent.com/teron131/youtube-toolkit/main/install.ps1 | iex
```

Each script installs what is missing of uv, FFmpeg, and Deno, the JavaScript runtime yt-dlp needs for YouTube: through Homebrew on macOS, installing Homebrew first if needed, or through winget on Windows. It then installs `youtube` with screenshots and frame downloads from this repository and runs `youtube doctor`; rerun it to update. Open a new terminal afterwards so `youtube` is on the path.

Without [Homebrew](https://brew.sh/) or [winget](https://learn.microsoft.com/en-us/windows/package-manager/winget/), install [uv](https://docs.astral.sh/uv/getting-started/installation/), [FFmpeg](https://ffmpeg.org/download.html), and [Deno](https://docs.deno.com/runtime/getting_started/installation/) from their sites. If screenshots fail on Windows with "DLL load failed", install the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). Windows on ARM is not supported, since the Chinese caption converter has no build for it, and Intel Macs cannot install the local embedding model or local speech-to-text, which need PyTorch.

From a clone, `uv run python scripts/install.py --vision` installs the working tree instead; add `--embeddings` for the local embedding model or `--stt` for local speech-to-text.

## Configuration

```bash
youtube setup
youtube setup --decisions
youtube doctor
```

Run `youtube` and open **Setup** to edit one section at a time. Key entry is masked. **Save** (Ctrl+S) applies only the visible settings. Blank fields keep their values, **Remove** marks a saved value for deletion, and **Discard** (Esc) cancels your edits in that section.

For terminal prompts, run `youtube setup` for all settings or choose groups with `--embeddings`, `--decisions`, `--stt`, or `--llm`. Both interfaces save to a user-only `.env` under `~/Library/Application Support/youtube-toolkit/` on macOS, `~/.config/youtube-toolkit/` on Linux, or `%APPDATA%/youtube-toolkit/` on Windows. Saved keys work on the next command without a restart. Shell variables take precedence, so if you changed your shell profile, relaunch `youtube` in a new terminal. `youtube doctor` checks readiness without the network.

> [!TIP]
> Any `*_API_KEY` setting can hold another variable's name instead of a key: enter `AI_GATEWAY_API_KEY` at the prompt to reuse that variable's value, read each time a command runs, so the key itself is never stored in the settings file.

| Variable | Used for | Default |
| --- | --- | --- |
| `DECISION_API_KEY` | Picking screenshots, and `decide`, with a decision model | |
| `DECISION_BASE_URL` | Any host serving TypeSafe's System One API | Vercel AI Gateway |
| `DECISION_MODEL` | The decision model; it must read images | `perplexity/pplx-decider-flash-v1.3` |
| `EMBEDDING_API_KEY` | Semantic search, and picking screenshots with Gemini Embedding 2 | |
| `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` | Any OpenAI-compatible embedding API | Gemini, `gemini-embedding-2` |
| `EMBEDDING_LOCAL_MODEL` | Embeddings without a key | `jinaai/jina-embeddings-v5-omni-small-retrieval` (non-commercial) |
| `STT_PROVIDER` | Cloud speech-to-text | `xai` |
| `STT_LOCAL_MODEL` | Speech-to-text without a key | `nvidia/parakeet-tdt-0.6b-v3` (European languages) |
| `LLM_API_KEY` | Refining, translating, and summarizing transcripts | |
| `LLM_BASE_URL`, `LLM_MODEL` | Any OpenAI-compatible chat API | Vercel AI Gateway, `openai/gpt-6-luna` |

Speech-to-text providers are `xai` (`XAI_API_KEY`), `elevenlabs` (`ELEVENLABS_API_KEY`), `vercel` (`AI_GATEWAY_API_KEY`), `openai` (`OPENAI_API_KEY`), and `gemini` (`GEMINI_API_KEY`).

## Usage

```bash
youtube video URL_OR_ID --transcript --timestamps
youtube video URL_OR_ID --transcript --translate zh-TW
youtube video URL_OR_ID --summary
youtube video URL_OR_ID --transcript --vision
youtube video URL_OR_ID --download --start 1:15 --end 2:30
youtube video --download --quality 2160p --batch clips.csv
youtube video URL_OR_ID --download frames --at 1:15 4:02
youtube video URL_OR_ID --download frames --every 10 --start 1:00:00 --end 2:00:00 --quality 360p
youtube video URL_OR_ID --comments "QUERY"
youtube video URL_OR_ID
youtube video URL_OR_ID URL_OR_ID --metadata
youtube search "langgraph tutorial" --limit 5 --max-duration 20:00
youtube search "reasoning models" --in-channels @OpenAI --days 30 --sort recency
youtube search "agent memory" --semantic chunk
youtube channel @OpenAI --last 5
youtube decide questions.json FRAMES_FOLDER
```

Every command and flag; an option nested inside a flag's brackets needs that flag:

```text
youtube video URL_OR_ID ...
        [--transcript [md|txt|json] [--timestamps] [--refine] [--stt | [--captions LANGUAGE] [--no-auto-captions]] [--translate [LANGUAGE]]]
        [--summary [LANGUAGE] [--stt | [--captions LANGUAGE] [--no-auto-captions]] [--translate [LANGUAGE]]]
        [--vision [--max-frames N] [--rows N] [--columns N] [--resolution 360p|540p|720p] [--no-timestamp-annotation] [--min-gap SECONDS] [--min-similarity COSINE] [--local-models-only] [--keep-work-files] [--start TIME] [--end TIME]]
        [--download [video|audio|frames|keyframes] [--quality 360p|480p|720p|1080p|1440p|2160p|4320p] [--at TIME ... | --every change|TIME] [--start TIME] [--end TIME] [--output PATH]]
        [--comments [QUERY] [--comment-limit N]]
        [--metadata]
        [--fresh]
youtube video --download [video|audio] --batch FILE|- [--quality ...] [--fresh]
youtube search QUERY ...
        [--semantic chunk|video] [--in-channels CHANNEL ...]
        [--limit N] [--sort relevance|recency|popularity]
        [--days N] [--uploaded-after DATE] [--uploaded-before DATE]
        [--min-views N] [--max-views N] [--min-duration TIME] [--max-duration TIME]
        [--include-channel-names TEXT ...] [--exclude-channel-names TEXT ...]
        [--include-titles TEXT ...] [--exclude-titles TEXT ...]
youtube channel CHANNEL [--last N] [--days N]
youtube decide QUESTIONS|- INPUT ...
youtube setup [--embeddings] [--decisions] [--stt] [--llm]
youtube stt-check [--cloud-test]
youtube doctor
```

Commands print JSON to stdout and each step as it starts to stderr, and `--help` lists each command's options.

Run `youtube` alone for the terminal interface. In **Video**, paste a URL or ID and add the outputs you want. With no outputs selected, Run shows the video's details. Removing an output keeps its draft but omits its options from the command. Shared options stay active as long as another selected output uses them.

Move with the arrows, toggle with Space, and press F1 for the focused option's help. The command stays visible below the form. **Copy CLI** copies it with shell quoting, and Ctrl+R runs it. Esc cancels a running command or returns to your edits after it finishes.

**Search** groups optional filters by topic. **Channel** lists uploads by count or date range. Select a result and press Enter to take it into Video. **Library** filters videos saved in this folder by title and opens their results without fetching anything. **Checks** contains `doctor` and `stt-check`. The standalone `youtube decide` command stays on the command line.

Results show transcripts and summaries as Markdown, metadata, comments, and screenshot picks as readable pages with their JSON a key away, and screenshots as thumbnails. A transcript has no Markdown or text file until you choose **Save as Markdown** or **Save as text** on it, there or in the Library. Copy individual comments, open a file or its folder, or preview it with Quick Look.

`video` is modular: each part flag saves its part as a file and adds the file's path to the output, keyed by part, with a few facts such as its length in characters, so the output stays short however long the content; any mix of parts shares one metadata fetch, and without flags it returns the metadata alone. Several videos, apart by spaces, commas, or lines, come back as a list, each with its own parts, or with its error while the others go on and the command fails in the end. The files live under `.youtube-toolkit/` in the working directory, which Git ignores. Each video has one folder, `videos/TITLE_ID/`: what you read or send is in `results/`, the JSON it is made from in `sources/`, and each screenshot alone in `frames/`. Every file is named for the video, as in `TITLE_transcript_en.md` or `TITLE_screenshots_page01.jpg`, so it still says what it is once you send it. Raw responses from YouTube are kept in `records/`.

Transcripts, rewrites, summaries, and screenshot picks made earlier with the same options come back without fetching or paying again, marked `reused`. `--fresh` makes every part of the call afresh, and a new model or toolkit version makes its part afresh too; either way the new result takes the old one's place.

- `--transcript` takes English captions when the video has them, even from an English dub, and otherwise those in the language spoken. In either language, YouTube's automatic captions come before the uploader's subtitles, and its machine-translated captions are never used. A video with no captions falls back to speech-to-text, when configured. `--captions LANGUAGE` takes another language, by code or English name in any case, such as `zh`, `zh-TW`, or `Chinese`; when the video has none in it, the error lists the languages it has, as `youtube video URL` does. `--no-auto-captions` takes the uploader's subtitles before the automatic captions in the same language, and `--stt` transcribes the sound even when captions exist. In the terminal, **Source** and **Caption language** make the same choices. `--refine` cleans it up with an LLM, and `--translate` translates it into English, or `--translate LANGUAGE` into another language. It is saved as Markdown under the video's facts, one sentence per line, or with `--timestamps` each caption line after its time, under the video's chapter titles when it has them; `--transcript txt` saves the same page as plain text instead, and `--transcript json` gives only the data both are made from, without fetching or rewriting it again.
- `--summary` summarizes the transcript with an LLM, in the transcript's language, the `--translate` language, or `--summary LANGUAGE`, and saved as Markdown; the transcript itself is given only with `--transcript`.
- `--vision` picks screenshots, ranked against the same transcript when `--transcript` is given, and lays them out at 540p in collages of three rows of two, each with its time beneath, or at the `--resolution` and in the grid that `--rows` and `--columns` set; `--no-timestamp-annotation` leaves the times out, and `--start` and `--end` limit it to part of the video.
- `--download` saves the video with its sound as an mp4 of up to 1080p, or the `--quality` you choose, or with `--download audio` the sound alone as an m4a, in the video's own folder unless `--output` says otherwise. The video is VP9, and SDR when there is a choice, which FFmpeg, browsers, and VLC open but QuickTime may not; sizes above 1080p serve as sources for editing, at several gigabytes an hour. `--download frames` saves JPEGs at that quality, each named by its time in the video: `--every change` a folder of one per visible change, caught finished, `--every TIME` a folder of the first frame at or after every such interval, and `--at TIME ...` the first frame at or after each time as its own JPEG. `--download keyframes` saves every keyframe. `--start` and `--end` keep a range, which opens on the first frame at or after the start, and with `--vision` a video downloaded at 720p or more over the same range is where the screenshots are picked. Names hold the quality and range, so what is already there for the same request comes back as it is unless `--fresh` downloads it again or a saved range is missing part of its picture or sound; frames at given times or an interval are fetched again one by one when missing or cropped in place. `--output PATH` saves one video or sound elsewhere under a name of your own, and a video's result gives its frames per second as `fps`, since a small size can have fewer than a large one. `--batch FILE` downloads many ranges, several at a time, from a CSV whose header names `video` and any of `start`, `end`, and `output`, an empty cell meaning the whole video or the usual name; each video is looked up once however many rows name it, and the output is a list in row order, each with its download or error.
- `--comments` samples the top 100 comments, or up to 1000 with `--comment-limit`, and keeps those containing the query.

`search` covers YouTube or the channels named with `--in-channels`. It defaults to at least 10,000 views when neither view bound is supplied, and to durations from 3 minutes to 8 hours. Explicit bounds are inclusive, so `--max-views 5000` keeps videos with up to 5,000 views. Search results include a remote `thumbnail` URL when the listing or metadata provides one. It reports on stderr how many videos each rule left out. `--semantic chunk` ranks caption passages with embeddings, and `--semantic video` returns their videos.

`channel` lists a channel's latest uploads: the last 10, `--last N`, or `--days N`.

`decide` is TypeSafe's decision SDK as a command: it asks the decision model your own questions about each request. An image, or each image in a folder such as the frames `--download frames --every TIME` saves, is a request of its own, and a JSON file lists requests in the SDK's state form, text and images together, each image written as `{"image": "PATH"}`: `[["FIRST frame:", {"image": "A.jpg"}, "SECOND frame:", {"image": "B.jpg"}], "TEXT"]` compares two frames and asks about a text alone. The questions file names each question in the decision SDK's own form, `{"NAME": {"type": "noul", "instructions": "..."}}`, where `noul` asks yes or no, `choice` picks one of the labels its `criteria` name, `score` rates on the rubric levels its `criteria` list, and `box` locates something on the models that offer it. The answers are saved under `.youtube-toolkit/decisions/`, each request's in the SDK's form with their cost, and the output gives the file's path, how many requests failed, and the total cost. Images go as they are, so frames at `--quality 360p` cost less than at 1080p.

## Refine and translate

![How refine and translate rewrite a transcript: with --timestamps each caption line is rewritten in its own slot on the timeline, and without it the lines regroup into sentences, then paragraphs under the chapter titles, through numbered model requests whose replies are matched by ID.](docs/rewrite-pipeline.svg)

Without `--timestamps`, the transcript comes back as paragraphs of complete sentences, under the video's chapter titles when it has them; with it, each caption line is rewritten on its own timestamps. `--refine` fixes typos, punctuation, and grammar slips and drops filler sounds such as "um", keeping the speaker's wording, and `--translate LANGUAGE` takes any wording the model understands, such as `zh-TW` or `Japanese`. Both spell names from the video's title and description. A transcript already in the requested language comes back unchanged unless `--refine` is given.

## Vision

![How vision picks frames: frames off the timeline every second, each unless a neighbour shows it fuller, without near-copies, cross-fades, blank frames, and sponsor spans, are picked by the decision model, else embeddings, else time slots, and land on collage pages, three rows of two by default.](docs/vision-pipeline.svg)

The first available route picks the frames. With `DECISION_API_KEY`, a decision model judges each frame's picture and, where there is speech, whether it shows what is being said, then keeps one view of each thing shown; a 26-minute video costs about a cent. Otherwise embeddings match frames to nearby speech, and without either, frames are spread over time. The picked frames are saved with a JSON file that lists each one's time, image, and why it was picked, so rerunning a video with only `--rows`, `--columns`, or a resolution no higher than before changed lays the same frames out again in seconds, without downloading or ranking; any other vision option, a higher resolution, a new ranking model, a new toolkit version, or `--fresh` picks afresh. Frames are always picked from 540p candidates: `--resolution 360p` shrinks the picks to save image tokens at the cost of small text and digits, and `--resolution 720p` decodes them again from the 720p download.

## Agent skill

The repository skill is [skills/youtube/SKILL.md](skills/youtube/SKILL.md).
