import PySimpleGUI as sg
from faster_whisper import WhisperModel
import os

# Load model once
MODEL_SIZE = "small"   # options: tiny, base, small, medium, large
model = WhisperModel(MODEL_SIZE, device="cpu")   # or "cuda" for GPU

layout = [
    [sg.Text("Select audio file (.wav/.mp3/.m4a)")],
    [sg.Input(key="-FILE-"), sg.FileBrowse()],
    [sg.Button("Transcribe")],
    [sg.Multiline(size=(80, 20), key="-OUTPUT-")],
]

window = sg.Window("Offline Whisper Transcriber", layout)

while True:
    event, values = window.read()

    if event == sg.WINDOW_CLOSED:
        break

    if event == "Transcribe":
        audio_file = values["-FILE-"]
        if not audio_file:
            sg.popup("Please select an audio file.")
            continue

        segments, info = model.transcribe(audio_file)

        transcription = ""
        for segment in segments:
            transcription += segment.text + " "

        window["-OUTPUT-"].update(transcription)
        sg.popup("Transcription Complete!")

window.close()
