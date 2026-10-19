# KBTU — one-take recording script

**Person A:** English and Kazakh. **Person B:** English only.

In the app choose **Two speakers**, **Auto** language, and **Automatic — Turbo +
Kazakh fine-tune**. Leave the pause threshold at **700 ms**.

Record the whole conversation as one file. Speak naturally, take turns, and
do not overlap. Read only the quoted lines. Follow bracketed directions
silently; do not read speaker names or instructions aloud.

## Conversation

### Person A

> Hello. Today we are talking about machine learning. I will explain my ideas in English and sometimes in Kazakh.

### Person B

> That sounds interesting. What does machine learning do?

### Person A

> Менің ойымша, машиналық оқыту өте пайдалы. Ол бұрынғы деректерді пайдаланып, болашақ нәтижелерді болжауға көмектеседі.

### Person B

> Can you explain that with a simple example in English?

### Person A

> Umm…

**[Pause for two seconds, then continue in the same turn.]**

> A computer can study past weather information and predict whether it will rain tomorrow.

### Person B

> I understand. But can the computer always make the right prediction?

### Person A

> No. I think machine learning can болжау future results, but its predictions can be wrong.

**[Keep the English–Kazakh–English sentence in one natural turn. Say “болжау”
as a Kazakh word; do not translate it into English.]**

### Person B

> Hmm…

**[Pause for two seconds, then continue in the same turn.]**

> We should check the results carefully before using them to make important decisions.

### Person A

> Иә, дұрыс айтасың. Нәтижелерді тексеру өте маңызды. Thank you for discussing this with me.

### Person B

> Thank you. That is the end of our discussion.

**[Both stay silent for five seconds, then stop recording.]**

## Review after this one recording

Upload the complete file and analyze it once with the settings above.

| Check | What to inspect |
| --- | --- |
| Speaker consistency | The same person keeps the same A/B label when returning. The app's letters may differ from the script's letters. |
| Bilingual speaker | Only Person A's transcript should contain Kazakh speech; Person B speaks only English. |
| Pauses | Look for the deliberate two-second pauses inside each person's turn. Time spent listening to the other person should not become a pause candidate. |
| Fillers | Check whether “umm” and “hmm” survive transcription. Only transcribed fillers can be detected. |
| Language switches | Inspect the sentence containing “болжау” and the final Kazakh-to-English turn. Candidates depend on ASR preserving both languages. |
| Word timestamps | Compare a few words and pause locations with audio playback. |
| Hallucinations | Check for invented sentences, especially during the final five seconds of silence. |

Keep the original audio on your laptop. Under **Details → Raw Analysis JSON**,
copy and save the full JSON as `two-speaker-analysis.json`. Share the audio and
that JSON with the assistant for review, plus any timestamps where you notice
an error. Do not include credentials.

This is one qualitative application test, not a WER benchmark. Missing fillers,
translated Kazakh words, missed switches and imperfect speaker boundaries are
possible; record what actually happens rather than expecting every candidate
to appear.
