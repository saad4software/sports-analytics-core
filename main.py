from detector import FootballCounter

def main():
    video_path = "sample.mp4"
    counter = FootballCounter()
    counter.process_video(video_path)

if __name__ == "__main__":
    main()