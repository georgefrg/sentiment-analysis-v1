import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()

class Analyzer:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url=os.getenv('GROQ_BASE_URL')
        )
        
        self.messages = [
            {
                'role':'system',
                'content':"classify the sentiment of the text as positive,negative or neutral"
            },
            {
                'role':'user',
                'content':"I Absolutely loved this restaurant!"
            },
            {
                'role':"assistant",
                'content':"sentiment:positive"
            },
            {
                'role':'user',
                'content':"The wait time was way too long"
            },
            {
                'role':"assistant",
                'content':"sentiment:negative"
            },
            {
                'role':"user",
                'content':"The experience was ok."
            },
            {
                'role':"assistant",
                'content':"sentiment:neutral"
            }
        ]
        
    def sentiment_analysis(self,text):
        response = self.llm.chat.completions.create(
            model=os.getenv("GROQ_MODEL"),
            temperature=0.1,
            messages = [
                *self.messages,
                { 'role':'user','content':text}
            ]
        )
        
        return response.choices[0].message.content

def main():
    analyzer = Analyzer()
    print(analyzer.sentiment_analysis("the movie is bad"))

if __name__ == '__main__':
    main()