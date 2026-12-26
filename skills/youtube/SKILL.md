---
name: youtube
description: Use the YouTube toolkit to search videos, list channel uploads, search comment text, read transcripts and metadata, extract visual context, scan long videos, download videos, their sound, or their frames, and ask a decision model your own typed questions about images, frames, or text, for one video or many at once, with each video's results saved as files in the working directory.
---

# YouTube

Run the installed `youtube` CLI from the task's directory; it saves what it fetches under `.youtube-toolkit/` there, which Git ignores. To test changes to the toolkit itself, run `uv run youtube` in its checkout. Commands print JSON to stdout, except `doctor`; stderr gets errors and `youtube:` lines naming each step as it starts or warning that lookups failed and a search may be missing videos.

Give one `video` command all the videos and one `search` all the queries, rather than looping over them. All `youtube` commands share one limit on how many lookups run at once, so starting many together only makes them wait, saying so on stderr. For the same reason, use these commands instead of calling `yt-dlp`, whose requests skip that limit and can get the machine blocked.

When YouTube blocks this machine, the command stops asking and its error says YouTube is refusing lookups. Wait, up to an hour or more, and do not retry in a loop or go around it.

Quote URLs: zsh rejects an unquoted `?`, and any shell cuts the command at `&`. An ID starting with `--` reads as an option, so pass it as a URL.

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

## Videos

```bash
youtube video URL_OR_ID --transcript --summary --vision --comments "QUERY" --metadata
youtube video URL_OR_ID
youtube video URL_OR_ID URL_OR_ID URL_OR_ID --transcript
youtube video "URL_OR_ID, URL_OR_ID" --metadata
```

| Argument | Required | Default | What it does |
| --- | --- | --- | --- |
| `URL_OR_ID ...` | Required |  | One video or more, each an 11-character ID or any YouTube URL, as separate arguments or in one string apart by spaces, commas, or lines; `--at` and `--in-channels` take theirs the same ways. Put them first, since an option that takes values, such as `--at` or `--translate`, reads what follows it as its own. |

`video` saves the parts its flags name in each video's own folder, `.youtube-toolkit/videos/TITLE_ID/`, with files to read or send in `results/`, the JSON they are made from in `sources/`, and each screenshot alone in `frames/`, all named for the video, and prints each file's `path` with a few facts, keyed as `transcript`, `summary`, `vision`, `download`, `comments`, and `metadata`, or the metadata alone without flags; combine flags to get several parts from one call. The output stays short however long the content, so check `characters` and read a long file in pieces with `sed`, `grep`, or `jq` rather than all at once. Transcripts, rewrites, summaries, and screenshot picks made earlier with the same options come back at once and free, with `reused: true`; `--fresh` makes every part of the call afresh, and what it makes takes the old result's place. Options for a part, such as `--timestamps`, require its flag; `--stt`, `--captions`, `--no-auto-captions`, and `--translate` also work with `--summary`, and `--start` and `--end` with `--vision`.

One video prints an object; several print a list, in the order given and without repeats:

```text
{"transcript": {"path": ..., "characters": ...}}

[{"url": "https://www.youtube.com/watch?v=ID", "transcript": {"path": ..., "characters": ...}},
 {"url": "https://www.youtube.com/watch?v=ID", "error": "..."}]
```

A video that fails leaves the others running, but the command then exits 1, after printing the whole list: use the entries without `error`. Run it again for the failed ones: transcripts, summaries, screenshots, and downloads already saved are reused. The options apply to every video, so give videos that need different options their own commands, except downloads of different ranges, which go in one `--batch` CSV.

### Transcript

```bash
youtube video URL_OR_ID --transcript
youtube video URL_OR_ID --transcript --timestamps
```

| Option | Required | Default | What it does |
| --- | --- | --- | --- |
| `--transcript [md\|txt\|json]` | Optional | Off; `md` when the format is left out | Saves the transcript as Markdown, the video's facts over one sentence per line under `##` chapter titles when the video has them, and gives its `path`, `characters`, `language`, and `source`. `txt` saves the same page as plain text without Markdown marks, for when the user wants a text file, and `json` gives only the data both are made from, with each caption line's `start_seconds`, `end_seconds`, and `text` under `.data.segments`. It takes English captions when the video has them, even from an English dub, and otherwise those in the language spoken. In either language, YouTube's automatic captions come before the uploader's subtitles, and its machine-translated captions are never used. A video with no captions falls back to speech-to-text, when configured. A speech-to-text transcript that ends over a minute before the video says so under `warnings`, and so does its summary. |
| `--timestamps` | Optional | Off: one sentence per line | Starts each caption line with its time, such as `[00:01:15]`. |
| `--stt` | Optional | Off: captions when there are any | Transcribes the sound instead of taking captions, which takes longer and fails if speech-to-text is not set up. It goes without the two caption options below. |
| `--captions LANGUAGE` | Optional | Off: English, else the language spoken | Takes the captions in LANGUAGE, a code or English name in any case, such as `zh`, `zh-TW`, or `Chinese`, or its closest variant. When the video has none in it, the command fails without trying speech-to-text, and the error lists the languages the video has. |
| `--no-auto-captions` | Optional | Off: automatic captions first | Takes the uploader's subtitles before the automatic captions in the same language. |
| `--refine` | Optional | Off | Cleans up recognition errors and filler words. |
| `--translate [LANGUAGE]` | Optional | Off; English when LANGUAGE is left out | Returns the transcript in LANGUAGE, written any way the model understands, such as `zh-TW` or `Japanese`. A transcript whose language code matches comes back unchanged unless `--refine` is also given. |

The default gives English whenever the video has it and suits most requests; `language` and `source` in the output say which captions came back. For the speaker's own words in a video that is not in English, name the language, as in `--captions Spanish`. When the user wants another language, try `--captions Chinese` before `--translate Chinese`: it is free and takes a translation the video already has, from the uploader's subtitles or from the automatic captions of a dubbed audio track, while `--translate` pays an LLM to write one. Try it without looking the languages up first, since the error lists them. When names or terms in the automatic captions look wrong, `--no-auto-captions` gives the uploader's subtitles if there are any, and `--stt` transcribes the sound afresh.

`--refine` and `--translate` work line by line on the captions' own timestamps with `--timestamps`, otherwise as paragraphs of complete sentences under the video's chapter titles. Use them when the user wants the full text to read or in another language, since reading a transcript to answer a question needs neither.

### Summary

```bash
youtube video URL_OR_ID --summary
youtube video URL_OR_ID --summary en
```

| Option | Required | Default | What it does |
| --- | --- | --- | --- |
| `--summary [LANGUAGE]` | Optional | Off; the `--translate` language, else the transcript's own, when LANGUAGE is left out | Saves a Markdown summary of the whole transcript, written by the LLM set up with `youtube setup --llm`, in LANGUAGE written any way the model understands, and gives its `path` and `characters`. |
| `--stt`, `--captions LANGUAGE`, `--no-auto-captions` | Optional | Off | Choose the transcript the summary is made from, as they do for `--transcript`. |
| `--translate [LANGUAGE]` | Optional | Off; English when LANGUAGE is left out | Sets the summary's language when `--summary` names none. |

It fetches the transcript without giving it unless `--transcript` is also given. Use it when the user wants a video summarized, especially a long one; a summary leaves details out, so answer specific questions from the transcript. It only condenses one video, so analysis and comparisons across videos are yours.

### Vision

```bash
youtube video URL_OR_ID --vision --max-frames 24
youtube video URL_OR_ID --transcript --vision --timestamps
```

| Option | Required | Default | What it does |
| --- | --- | --- | --- |
| `--vision` | Optional | Off | Downloads up to two hours of the video, picks screenshots, and gives the paths of the `collages` pages, the number of `frames`, and the `path` of the JSON that lists each screenshot's time, its own image as `image_path`, and why it was picked. |
| `--max-frames N` | Optional | 96 | Returns at most N screenshots, from 1 to 96; the result can be shorter. |
| `--rows N` | Optional | 3 | Sets the rows of screenshots on each collage page, from 1 to 3. |
| `--columns N` | Optional | 2 | Sets the screenshots in each row, from 1 to 3. |
| `--resolution 360p\|540p\|720p` | Optional | 540p | Sets each screenshot's resolution; 360p saves image tokens but loses small text and digits, and 720p shows more detail for small text. |
| `--no-timestamp-annotation` | Optional | Off: each screenshot shows its time beneath | Leaves the times out of the collages. |
| `--min-gap SECONDS` | Optional | None with the decision model; otherwise 10 | Keeps screenshots at least that far apart. |
| `--min-similarity COSINE` | Optional | Tuned for the ranking model | Sets how closely a frame must match the speech when embeddings rank, from -1 to 1. |
| `--local-models-only` | Optional | Off | Skips the decision model, the embedding API, and speech-to-text, ranking against captions with the local embedding model or else taking evenly spaced frames; the video and captions still come from YouTube. |
| `--keep-work-files` | Optional | Off: files are deleted | Keeps the downloaded video and candidate frames in the video's `work/` folder. |
| `--start TIME`, `--end TIME` | Optional | The whole video | Picks screenshots only from that part, given as seconds, `MM:SS`, or `HH:MM:SS`, with a fraction if needed such as `1:15.25`, and downloads only that part. |

Use `--vision` when pictures add context, and read the collages alongside the transcript, or open the screenshots one by one from the `image_path` of each when a collage is too small to read. A run usually takes a few minutes, mostly the download, and the defaults suit most videos; for one part of a long video, `--start` and `--end` make it faster and cheaper. To change only the layout, rerun with new `--rows`, `--columns`, or a resolution no higher than before, and the same other options: the earlier picks are laid out again, which takes seconds and costs nothing, and `--fresh` picks again instead. With `--transcript`, vision ranks against that same transcript.

### Download

```bash
youtube video URL_OR_ID --download
youtube video URL_OR_ID --download audio --start 1:15 --end 2:30
youtube video URL_OR_ID --download --start 1:15 --end 2:30 --output clips/play.mp4
youtube video --download --quality 2160p --batch clips.csv
youtube video URL_OR_ID --download frames --every change --start 10:00 --end 15:00
youtube video URL_OR_ID --download frames --at 1:15 4:02
youtube video URL_OR_ID --download frames --every 10 --start 1:00:00 --end 2:00:00 --quality 360p
```

| Option | Required | Default | What it does |
| --- | --- | --- | --- |
| `--download [video\|audio\|frames\|keyframes]` | Optional | Off; `video` when left out | Saves the video with its sound as an mp4, the sound alone as an m4a, the JPEGs that `--every` or `--at` chooses, or a folder of every keyframe, all in the video's own folder: single files in `results/`, such as `TITLE_1080p.mp4`, and many frames in a folder of their own, such as `keyframes_1080p/` or `frames_360p_every10s/`, with any range in the name; `download` holds the file or folder `path`, its `bytes` or number of `frames`, and `reused` when an earlier download of the same request came back instead, and for a video its frames per second as `fps`; a range missing part of its picture or sound is downloaded again. Frames are named by their time in the video, such as `TITLE_00h01m02.812s.jpg`, so they list in time order. |
| `--quality 360p\|480p\|720p\|1080p\|1440p\|2160p\|4320p` | Optional | 1080p | Caps the video's resolution and sets the frames' size; the sound is the same at every level. The video is VP9, which QuickTime may not open. |
| `--at TIME ...` | `--download frames` needs it or `--every` | Off | Saves the first frame at or after each time, keyframe or not, as its own JPEG named for the time instead of a folder; `download` is then a list with a `path` and `reused` per time. Takes no `--start` or `--end`. |
| `--every change` | `--download frames` needs it or `--at` | Off | Saves one frame per visible change, caught finished, from `--start` to `--end`, as one folder of JPEGs named by time; it downloads that part of the video to find them. |
| `--every TIME` | `--download frames` needs it or `--at` | Off | Saves the first frame at or after every TIME, such as `10` or `0.5` seconds, keyframe or not, from `--start` to `--end`, up to 3600 of them, as one folder of JPEGs named by time, without downloading the rest. |
| `--start TIME` | Optional | The beginning | Keeps the video from this time, as seconds, `MM:SS`, or `HH:MM:SS`, with a fraction if needed such as `1:15.25`; a video opens on the first frame at or after it. |
| `--end TIME` | Optional | The end | Keeps the video up to this time. |
| `--output PATH` | Optional, one video, `--download video` or `audio` | The video's own folder | Saves there instead, ending in `.mp4` or `.m4a` as the kind does. A file already there that holds the range comes back as it is, so the name should change with the video, quality, and range. |
| `--batch FILE` | Instead of URLs, with `--download video` or `audio` | Off | Downloads every range a CSV lists, several at a time, from a file or from standard input for `-`. Its header names `video` and any of `start`, `end`, and `output`, one row per range, an empty cell meaning the whole video or the usual name. Each video is looked up once however many rows name it, so many clips of one broadcast cost one lookup; the output is a list in row order, each with `url`, `start`, `end`, and its `download` or `error`, and the command fails at the end if any row did. |

Use it when the user wants the file itself, or to hand a video or its sound to another tool, such as a model that watches video: 360p or 480p uploads much faster and loses little for a model. For a source to edit, take the tallest quality the video has, even for a 1080p result, since YouTube gives its taller streams several times the bits; a 4K hour runs to about 10 GB, so fetch only the ranges you will use. With `--start` and `--end`, only that range is fetched, so take the times from the transcript to clip one moment. With `--vision`, a video downloaded at 720p or more over the same range is where the screenshots are picked from, so the video downloads once.

To look through a video yourself, download its frames rather than `--vision`'s curated screenshots: `frames --every change` keeps every visible change at full quality with no model involved, `keyframes` keeps every keyframe, blank and repeated ones included, and `frames --at` fetches the frames at times the transcript points to in seconds, without downloading the rest. Match frame names to transcript timestamps to see what was on screen as something was said.

To find a moment in a long video without downloading it, scan it at a low quality, scan closer around what you found, then download the range:

```bash
youtube video URL_OR_ID --download frames --every 10 --start 1:00:00 --end 2:00:00 --quality 360p
youtube video URL_OR_ID --download frames --every 0.5 --start 1:23:40 --end 1:24:10 --quality 720p
youtube video URL_OR_ID --download video --quality 2160p --start 1:23:48 --end 1:24:06
```

The frames are exact and full size, and the toolkit never crops them. Crop and tile them yourself with FFmpeg or Pillow, for example to a score bar, sixty to a sheet, with each frame's time from its name, and save the result as new files outside the frames folder. A wrong crop then costs only another crop. If a scan stops partway, or frames were deleted or cropped in place, run the same command again: it fetches only those, for `--every` and `--at` alike. A downloaded video is not checked that way, so never crop over it; only `--fresh` brings it back.

### Comments

```bash
youtube video URL_OR_ID --comments "QUERY"
youtube video URL_OR_ID --comments "QUERY" --comment-limit 250
```

| Option | Required | Default | What it does |
| --- | --- | --- | --- |
| `--comments [QUERY]` | Optional | Off; the whole sample when QUERY is left out | Samples top-level comments in YouTube's Top order and keeps those containing QUERY as a case-insensitive literal substring. |
| `--comment-limit N` | Optional | 100 | Samples N comments, up to 1000. |

An empty list means no match in the sample, not on the whole video, so raise `--comment-limit` for coverage.

### Metadata

```bash
youtube video URL_OR_ID --metadata
jq '.most_replayed | map(select(.start_seconds > 60)) | sort_by(-.intensity) | .[:5]' PATH
```

| Option | Required | Default | What it does |
| --- | --- | --- | --- |
| `--metadata` | Optional | Off, but on when no other part is asked for | Saves the video's facts, including the description, `tags`, `chapters`, the largest picture as `width`, `height`, and `fps`, the `most_replayed` spans, and the languages of the `captions`, each code with its name, which the output shows too. |

The `most_replayed` spans cover the whole video, each with an `intensity` of up to 1, and are empty when the video has too few views. They show where viewers went back, which is where to scan first; skip the opening, which every viewer plays.

## Search

```bash
youtube search "langgraph tutorial" --limit 5 --max-duration 20:00
youtube search "reasoning models" --in-channels @OpenAI @Anthropic --days 30 --sort recency
youtube search "agent memory" --semantic chunk --limit 5
```

| Option | Required | Default | What it does |
| --- | --- | --- | --- |
| `QUERY ...` | Required, unless `--in-channels` is given without `--semantic` |  | Searches for each query and interleaves their results. |
| `--semantic RESULT` | Optional | Off: YouTube's own search | Ranks chunks of captions by meaning with embeddings and returns the chunks (`chunk`) or their videos (`video`). |
| `--in-channels CHANNEL ...` | Optional | All of YouTube | Searches only these channels' uploads, each a URL, handle, or ID. |
| `--limit N` | Optional | 10, or 30 inside channels | Returns at most N results. |
| `--sort ORDER` | Optional | `relevance`, or `recency` inside channels without `--semantic` | Orders by `relevance`, `recency`, or `popularity`; a plain search across YouTube cannot sort by recency. |
| `--days N` | Optional | Any age | Keeps videos uploaded within the last N days. |
| `--uploaded-after DATE` | Optional | Any date | Keeps videos uploaded on or after DATE, given as `YYYY-MM-DD` or a number of days ago. |
| `--uploaded-before DATE` | Optional | Any date | Keeps videos uploaded on or before DATE, given the same way, so `--uploaded-after 30 --uploaded-before 7` keeps those from 30 to 7 days ago. |
| `--min-views N` | Optional | 10,000 if neither view bound is supplied | Keeps videos with at least N views. |
| `--max-views N` | Optional | Any count | Keeps videos with at most N views. |
| `--min-duration TIME` | Optional | 3:00 | Keeps videos at least that long, as seconds, `MM:SS`, or `HH:MM:SS`. |
| `--max-duration TIME` | Optional | 8:00:00 | Keeps videos at most that long. |
| `--include-channel-names TEXT ...` | Optional | No filter | Keeps videos whose channel name or handle contains every TEXT. |
| `--exclude-channel-names TEXT ...` | Optional | No filter | Drops videos whose channel name or handle contains any TEXT. |
| `--include-titles TEXT ...` | Optional | No filter | Keeps videos whose title contains every TEXT. |
| `--exclude-titles TEXT ...` | Optional | No filter | Drops videos whose title contains any TEXT. |

Search results include a remote `thumbnail` URL when the listing or video metadata provides one.

A `left out` line on stderr counts the videos that each rule removed from what YouTube returned, with the option to change. Override the view and length defaults when the task needs small or short videos, or when that line shows they removed what you were looking for. Across YouTube, the date options go to YouTube's own search, which keeps videos by date without showing it, so their `upload_date` is usually null; inside channels, date options and recency sorting are slower because they fetch each video's metadata. Put the query before any option that takes a list, or it is read as one more item of the list.

## Channels

```bash
youtube channel @OpenAI --last 5
youtube channel @OpenAI --days 7
```

| Option | Required | Default | What it does |
| --- | --- | --- | --- |
| `CHANNEL` | Required |  | Lists this channel's recent uploads; a URL, handle, or channel ID. |
| `--last N` | Optional | 10 | Returns the latest N uploads. |
| `--days N` | Optional | Off | Returns every upload from the last N days instead, and `--last` no longer caps the result. Uploads whose lookup fails are left out, counted under `warnings` with the first reason. |

## Decide

```bash
youtube video URL_OR_ID --download frames --every 2 --start 10:00 --end 40:00 --quality 360p
youtube decide questions.json FRAMES_FOLDER
youtube decide questions.json requests.json
youtube decide - IMAGE IMAGE < questions.json
```

`decide` is TypeSafe's decision SDK as a command: it asks the decision model saved with `youtube setup --decisions` your own questions about each request, which sees only what it holds. Image files, and folders whose JPEG and PNG images go in name order, which for downloaded frames is time order, make a request of each image. A JSON file lists requests in the SDK's state form, where text, objects, and images mix, each image written as `{"image": "PATH"}` from the working directory: `[["FIRST frame:", {"image": "A.jpg"}, "SECOND frame:", {"image": "B.jpg"}], "TEXT"]` compares two frames and asks about a text alone. The model tells a request's images apart only by the text before each, so label them and name those labels in the questions. Write the questions as a JSON object naming each question in the decision SDK's own dictionary form, `{"NAME": {"type": "noul", "instructions": "QUESTION"}}`:

| `type` | Also takes | Answers |
| --- | --- | --- |
| `noul` | `instructions`: a yes-or-no question | `noul`: the probability of yes |
| `choice` | `criteria`: `{"LABEL": "what it means", "LABEL": null}` | `choice`: the likeliest label, with its `confidence` and every label's `probabilities` |
| `score` | `criteria`: the rubric's levels, lowest first | `score`: the expected level, counting the first as 0 and possibly between levels, with `confidence`, `probabilities`, and the `legend` |
| `box` | `instructions`: what to find | `box`: its `top`, `bottom`, `left`, and `right` edges as fractions of the image's height and width; only some models offer it, and the rest fail the request |

The answers are saved as a JSON list under `.youtube-toolkit/decisions/`, each request in the order given as its `input`, with each image's path made absolute, its `answers` keyed by question name, and `cost_usd`, or with `error` if it failed. The output gives that file's `path`, the number of `requests` and of those `failed`, and the total `cost_usd`; the command fails if any request did, and when every request fails it gives their first error alone, with no file. Images go as they are, so download frames at `--quality 360p` unless small text matters. A probability says how sure the model is, not how much there is, so rank by degree with `score`. Find where something starts or stops by reading single frames' answers in time order, with each frame's time in its name, or by asking about neighbouring frames in pairs.

## Setup

Install from the toolkit's checkout with `uv run python scripts/install.py`, adding `--vision` (screenshots, frame downloads, and `decide`), `--embeddings`, or `--stt` as needed; vision, speech-to-text, and downloads also need `ffmpeg`.

| Command | What it does |
| --- | --- |
| `youtube setup` | Saves keys and model settings, or one group with `--embeddings`, `--decisions`, `--stt`, or `--llm`. Keys go through hidden prompts, so let the user type secrets themselves and never echo them into commands or chat. |
| `youtube doctor` | Checks readiness without the network. |
| `youtube stt-check` | Reports the speech-to-text setup and, for a local model, downloads it and checks that it runs. |
| `youtube stt-check --cloud-test` | Also sends a recording the provider bills, so run it only when asked to verify the key. |
