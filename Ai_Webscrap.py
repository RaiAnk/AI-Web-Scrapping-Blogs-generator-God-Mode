from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
import time
import json
import os
import re
import requests
import datetime
from urllib.parse import urlencode, quote_plus, urlparse
from docling.document_converter import DocumentConverter
from PIL import Image
from io import BytesIO
import subprocess
import sys
import signal
import atexit
import ollama
from pathlib import Path
from typing import Optional, Dict, Any

class OllamaManager:
    """Manage Ollama server and chat interactions"""

    def __init__(self, ollama_path: str = "./Ollama", host: str = "127.0.0.1", port: int = 11434):
        """
        Initialize Ollama Manager

        Args:
            ollama_path: Path to Ollama executable directory
            host: Host address for Ollama server
            port: Port for Ollama server
        """
        self.ollama_path = Path(ollama_path).resolve()
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self.ollama_process = None

        # Determine the executable name based on OS
        if sys.platform == "win32":
            self.ollama_exe = self.ollama_path / "ollama.exe"
        else:
            self.ollama_exe = self.ollama_path / "ollama"

        # Register cleanup on exit
        atexit.register(self.stop_server)

    def is_server_running(self) -> bool:
        """Check if Ollama server is already running using a lightweight health check."""
        try:
            response = requests.get(self.base_url, timeout=2)
            # A healthy server responds with 200 and a specific message
            return response.status_code == 200 and "Ollama is running" in response.text
        except requests.exceptions.RequestException:
            # This catches connection errors, timeouts, etc.
            return False

    def start_server(self) -> bool:
        """Start Ollama server in background"""
        if self.is_server_running():
            print(f"✓ Ollama server already running on {self.base_url}")
            return True

        if not self.ollama_exe.exists():
            raise FileNotFoundError(f"Ollama executable not found at {self.ollama_exe}")

        print(f"Starting Ollama server from {self.ollama_exe}...")

        try:
            # Set environment variables for the server
            env = os.environ.copy()
            env['OLLAMA_HOST'] = self.host
            env['OLLAMA_PORT'] = str(self.port)

            # Start Ollama serve command
            if sys.platform == "win32":
                # Windows: Use CREATE_NEW_PROCESS_GROUP to run in background
                self.ollama_process = subprocess.Popen(
                    [str(self.ollama_exe), "serve"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                )
            else:
                # Unix/Linux/Mac: Use preexec_fn to detach the process
                self.ollama_process = subprocess.Popen(
                    [str(self.ollama_exe), "serve"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    preexec_fn=os.setsid
                )

            # Wait for the server to become ready
            max_retries = 30
            for i in range(max_retries):
                time.sleep(1)
                if self.is_server_running():
                    print(f"✓ Ollama server started successfully on {self.base_url}")
                    return True
                # Provide feedback while waiting
                print(f"\r  Waiting for server... ({i+1}/{max_retries})", end="", flush=True)
            
            print() # Newline after waiting
            raise TimeoutError("Ollama server failed to start within the timeout period")

        except Exception as e:
            print(f"\n✗ Failed to start Ollama server: {e}")
            self.stop_server()
            return False

    def stop_server(self):
        """Stop the Ollama server if this script started it"""
        if self.ollama_process:
            print("Stopping Ollama server...")
            try:
                if sys.platform == "win32":
                    # Terminate the process group on Windows
                    subprocess.call(['taskkill', '/F', '/T', '/PID', str(self.ollama_process.pid)])
                else:
                    # Terminate the process group on Unix-like systems
                    os.killpg(os.getpgid(self.ollama_process.pid), signal.SIGTERM)
                
                self.ollama_process.wait(timeout=10)
                print("✓ Ollama server stopped")
            except Exception as e:
                print(f"Warning: Error stopping server gracefully: {e}. Forcing kill.")
                try:
                    self.ollama_process.kill()
                except Exception as kill_e:
                    print(f"Warning: Could not force kill server: {kill_e}")
            finally:
                self.ollama_process = None

    def pull_model(self, model_name: str) -> bool:
        """
        Pull/download a model, but only if it's not already available locally.
        This version uses a more robust check to see if the model exists.
        """
        print(f"Checking for model '{model_name}'...")
        try:
            # A more reliable way to check for a model is to request its details.
            # If it doesn't exist, it will throw a ResponseError.
            ollama.show(model_name)
            print(f"✓ Model '{model_name}' is already available locally.")
            return True
        except ollama.ResponseError as e:
            # A 404 status code means the model is not found, so we should pull it.
            if e.status_code == 404:
                print(f"  Model not found. Pulling '{model_name}'... (this may take a while)")
                try:
                    # Use stream=True to get progress updates
                    current_status = ""
                    for progress in ollama.pull(model_name, stream=True):
                        status = progress.get('status', '')
                        if status != current_status:
                            print(f"\n  {status}", end='', flush=True)
                            current_status = status
                        
                        if 'total' in progress and 'completed' in progress:
                            total = progress['total']
                            completed = progress['completed']
                            percent = (completed / total * 100) if total > 0 else 0
                            bar = '#' * int(percent / 5) + '.' * (20 - int(percent / 5))
                            print(f"\r  {current_status} [{bar}] {percent:.2f}%", end='', flush=True)

                    print(f"\n✓ Model '{model_name}' pulled successfully.")
                    return True
                except Exception as pull_error:
                    print(f"\n✗ Failed to download model '{model_name}': {pull_error}")
                    return False
            else:
                # Handle other API errors (e.g., server not responding correctly)
                print(f"✗ API Error when checking for model: {e.error}")
                return False
        except Exception as e:
            # Handle other unexpected errors (e.g., network issues)
            print(f"✗ An unexpected error occurred: {e}")
            return False

    def generate(self, model_name: str, prompt: str, **kwargs) -> str:
        """
        Generate a response using the simpler generate API

        Args:
            model_name: Name of the model
            prompt: Text prompt
            **kwargs: Additional parameters (temperature, top_k, top_p, etc.)

        Returns:
            Generated response
        """
        try:
            response = ollama.generate(
                model=model_name,
                prompt=prompt,
                stream=False,
                **kwargs
            )
            return response['response']
        except Exception as e:
            return f"Error: {e}"

    def chat_single(self, model_name: str, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Send a single message and get response

        Args:
            model_name: Name of the model
            prompt: User prompt
            system_prompt: Optional system prompt

        Returns:
            Model response as string
        """
        messages = []

        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})

        messages.append({'role': 'user', 'content': prompt})

        try:
            response = ollama.chat(
                model=model_name,
                messages=messages,
                stream=False
            )
            return response['message']['content']
        except Exception as e:
            return f"Error: {e}"


class GoogleScraper:
    def __init__(self):
        self.setup_driver()
        
    def setup_driver(self):
        chrome_options = Options()
        # Performance optimizations
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--disable-extensions')
        chrome_options.add_argument('--headless')
        chrome_options.add_argument('--disable-notifications')
        chrome_options.add_argument('--incognito')
        chrome_options.add_argument('--disable-blink-features=AutomationControlled')
        chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
        
        self.driver = webdriver.Chrome(options=chrome_options)
        self.wait = WebDriverWait(self.driver, 10)

    def build_url(self, query, page=0, search_type='web'):
        """Build URL based on search type"""
        base_url = 'https://www.google.com/search'
        params = {
            'q': query,
            'start': page * 10,
        }
        
        if search_type == 'youtube':
            params['udm'] = '7'  # YouTube video search parameter
        elif search_type == 'news':
            params['tbm'] = 'nws'  # News search parameter
            
        return f"{base_url}?{urlencode(params, quote_via=quote_plus)}"

    def extract_web_results(self, soup):
        """Extract regular web search results"""
        results = []
        search_divs = soup.find_all('div', class_='g')
        
        for div in search_divs:
            try:
                link_elem = div.find('a')
                title_elem = div.find('h3')
                
                if link_elem and title_elem:
                    url = link_elem.get('href', '')
                    if url.startswith('http'):
                        results.append({
                            'title': title_elem.text,
                            'url': url,
                            'type': 'web'
                        })
            except Exception as e:
                print(f"Error extracting web result: {e}")
                continue
                
        return results

    def extract_youtube_results(self, soup):
        """Extract YouTube video results"""
        results = []
        video_divs = soup.find_all('div', {'class': 'g'})
        
        for div in video_divs:
            try:
                # Look for video-specific elements
                video_link = div.find('a', {'href': lambda x: x and 'youtube.com/watch' in x})
                if video_link:
                    title = div.find('h3')
                    if title:
                        results.append({
                            'title': title.text,
                            'url': video_link['href'],
                            'type': 'youtube'
                        })
            except Exception as e:
                print(f"Error extracting YouTube result: {e}")
                continue
                
        return results

    def extract_news_results(self, soup):
        """Extract news article results"""
        results = []
        news_divs = soup.find_all('div', {'class': ['SoaBEf', 'WlydOe']})
        
        for div in news_divs:
            try:
                link = div.find('a')
                title = div.find('div', {'class': ['n0jPhd', 'mCBkyc']})
                source = div.find('div', {'class': 'CEMjEf'})
                
                if link and title:
                    results.append({
                        'title': title.text,
                        'url': link['href'],
                        'source': source.text if source else 'Unknown',
                        'type': 'news'
                    })
            except Exception as e:
                print(f"Error extracting news result: {e}")
                continue
                
        return results

    def scrape(self, query, search_type='web', num_pages=1):
        """Main scraping method"""
        all_results = []
        
        try:
            for page in range(num_pages):
                print(f"Scraping {search_type} page {page + 1}...")
                url = self.build_url(query, page, search_type)
                self.driver.get(url)
                time.sleep(2)  # Short delay for page load
                
                try:
                    # Wait for results to load
                    if search_type == 'news':
                        self.wait.until(EC.presence_of_element_located((By.CLASS_NAME, 'SoaBEf')))
                    else:
                        self.wait.until(EC.presence_of_element_located((By.ID, 'search')))
                    
                    soup = BeautifulSoup(self.driver.page_source, 'html.parser')
                    
                    # Extract based on search type
                    if search_type == 'web':
                        results = self.extract_web_results(soup)
                    elif search_type == 'youtube':
                        results = self.extract_youtube_results(soup)
                    elif search_type == 'news':
                        results = self.extract_news_results(soup)
                        
                    all_results.extend(results)
                    
                except Exception as e:
                    print(f"Error on page {page + 1}: {e}")
                    continue
                
                time.sleep(1)
                
        except Exception as e:
            print(f"Major error occurred: {e}")
            
        finally:
            self.driver.quit()
            return all_results


class ContentProcessor:
    def __init__(self, ollama_manager: OllamaManager, model_name: str = "gemma:2b"):
        """
        Initialize ContentProcessor with Ollama integration
        
        Args:
            ollama_manager: An instance of OllamaManager
            model_name: The Ollama model to use for article generation
        """
        self.converter = DocumentConverter()
        self.ollama_manager = ollama_manager
        self.model_name = model_name
        self.min_text_length = 1000  # Minimum text length to consider sufficient content
        self.blogs_folder = "blogs"
        
        # Create blogs folder if it doesn't exist
        if not os.path.exists(self.blogs_folder):
            os.makedirs(self.blogs_folder)
    
    def convert_url_to_text(self, url):
        """Convert a webpage to text using docling"""
        try:
            print(f"Converting URL to text: {url}")
            result = self.converter.convert(url)
            return result.document.export_to_text()
        except Exception as e:
            print(f"Error converting URL to text: {e}")
            return ""
    
    def extract_main_image(self, url):
        """Extract the main image from a webpage"""
        try:
            print(f"Extracting main image from: {url}")
            response = requests.get(url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            })
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # List of potential image containers or patterns
            potential_images = []
            
            # Look for Open Graph image (often used for social media sharing)
            og_image = soup.find('meta', property='og:image')
            if og_image and og_image.get('content'):
                potential_images.append({
                    'url': og_image['content'],
                    'score': 100  # High priority for OG images
                })
            
            # Look for large images in the content
            for img in soup.find_all('img'):
                src = img.get('src')
                if not src:
                    continue
                
                # Make relative URLs absolute
                if not src.startswith(('http://', 'https://')):
                    parsed_url = urlparse(url)
                    base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
                    if src.startswith('/'):
                        src = f"{base_url}{src}"
                    else:
                        path = '/'.join(parsed_url.path.split('/')[:-1])
                        src = f"{base_url}{path}/{src}"
                
                # Calculate score based on image attributes
                score = 0
                
                # Check if it's in a figure or article tag
                if img.find_parent('figure') or img.find_parent('article'):
                    score += 30
                
                # Check image dimensions from attributes
                width = img.get('width')
                height = img.get('height')
                if width and height:
                    try:
                        w, h = int(width), int(height)
                        size = w * h
                        score += min(size / 10000, 50)  # Cap at 50 points
                    except ValueError:
                        pass
                
                # Check if image has alt text (suggesting it's important)
                if img.get('alt'):
                    score += 10
                
                # Avoid small, icon-like images
                if 'icon' in src.lower() or 'logo' in src.lower():
                    score -= 30
                
                potential_images.append({
                    'url': src,
                    'score': score
                })
            
            # Sort images by score
            sorted_images = sorted(potential_images, key=lambda x: x['score'], reverse=True)
            
            if sorted_images:
                best_image_url = sorted_images[0]['url']
                print(f"Found main image: {best_image_url}")
                return best_image_url
            
            return None
        except Exception as e:
            print(f"Error extracting main image: {e}")
            return None
    
    def generate_article(self, text, title, image_url=None):
        """Generate a news article using Ollama"""
        try:
            print(f"Generating article for: {title}")
            
            # Create a system prompt for journalistic writing
            system_prompt = """You are a professional news journalist. Write clear, factual, and engaging news articles. 
            Structure your articles with a compelling introduction, detailed body paragraphs, and a conclusion. 
            Use professional journalistic style and maintain objectivity."""
            
            # Create a prompt for the article generation
            prompt = f"""
            Write a complete, detailed news article based on the following information.
            The article should be professional, factual, and comprehensive.
            
            Title: {title}
            
            Source Information:
            {text[:3000]}  # Limit text length to avoid oversized requests
            
            Requirements:
            1. Write a compelling introduction that hooks the reader
            2. Include relevant details and context from the source information
            3. Structure the article with clear paragraphs
            4. Add analysis or implications if relevant
            5. Write a concluding paragraph that summarizes key points
            6. Aim for approximately 500-800 words
            
            Write the article now:
            """
            
            # Generate article using Ollama
            article_text = self.ollama_manager.chat_single(
                model_name=self.model_name,
                prompt=prompt,
                system_prompt=system_prompt
            )
            
            if article_text and not article_text.startswith("Error:"):
                return article_text
            else:
                print(f"Ollama generation error: {article_text}")
                return None
                
        except Exception as e:
            print(f"Error generating article: {e}")
            return None
    
    def save_as_html(self, article_text, title, url, image_url=None, source=None):
        """Save the article as an HTML file using a professional template with Tailwind CSS"""
        try:
            print(f"Saving article as HTML: {title}")
            
            # Create a sanitized filename
            filename = re.sub(r'\W+', '-', title.lower())
            filepath = os.path.join(self.blogs_folder, f"{filename[:50]}.html")
            
            # Parse the article text into paragraphs
            paragraphs = article_text.strip().split('\n\n')
            paragraphs_html = '\n'.join([f'<p class="mb-4 leading-relaxed">{p}</p>' for p in paragraphs if p.strip()])
            
            # Format current date
            current_date = datetime.datetime.now().strftime("%B %d, %Y")
            
            # Source attribution
            source_html = f'<div class="text-sm text-gray-500 mb-6">Source: {source or "Various sources"} | <a href="{url}" class="text-blue-500 hover:underline" target="_blank">Original article</a></div>'
            
            # Image HTML
            image_html = ""
            if image_url:
                image_html = f'''
                <div class="mb-8">
                    <img src="{image_url}" alt="{title}" class="w-full h-auto rounded-lg shadow-lg" />
                    <p class="text-sm text-gray-500 mt-2">Image source: {source or "Original publisher"}</p>
                </div>
                '''
            
            # Create HTML template with Tailwind CSS
            html_template = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=Merriweather:wght@300;400;700&family=Open+Sans:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        body {{
            font-family: 'Open Sans', sans-serif;
        }}
        h1, h2, h3, h4, h5, h6 {{
            font-family: 'Merriweather', serif;
        }}
        .article-content p {{
            margin-bottom: 1.5rem;
        }}
        .article-content a {{
            color: #2563eb;
            text-decoration: underline;
        }}
    </style>
</head>
<body class="bg-gray-50">
    <header class="bg-white shadow-md">
        <div class="container mx-auto px-4 py-6">
            <div class="flex justify-between items-center">
                <div class="text-2xl font-bold text-gray-800">NewsNet AI</div>
                <nav>
                    <ul class="flex space-x-6">
                        <li><a href="#" class="text-gray-600 hover:text-gray-900">Home</a></li>
                        <li><a href="#" class="text-gray-600 hover:text-gray-900">Business</a></li>
                        <li><a href="#" class="text-gray-600 hover:text-gray-900">Technology</a></li>
                        <li><a href="#" class="text-gray-600 hover:text-gray-900">Politics</a></li>
                        <li><a href="#" class="text-gray-600 hover:text-gray-900">World</a></li>
                    </ul>
                </nav>
            </div>
        </div>
    </header>

    <main class="container mx-auto px-4 py-8">
        <article class="max-w-4xl mx-auto bg-white rounded-xl shadow-md overflow-hidden">
            <div class="p-8">
                <div class="uppercase tracking-wide text-sm text-indigo-500 font-semibold mb-2">AI Generated Article</div>
                <h1 class="text-3xl font-bold text-gray-900 mb-4">{title}</h1>
                <div class="flex items-center mb-6">
                    <span class="text-gray-500">{current_date}</span>
                    <span class="mx-2 text-gray-300">|</span>
                    <span class="text-gray-500">Generated by Ollama AI</span>
                </div>
                
                {source_html}
                
                {image_html}
                
                <div class="article-content prose lg:prose-xl max-w-none">
                    {paragraphs_html}
                </div>
                
                <div class="mt-12 pt-8 border-t border-gray-200">
                    <h3 class="text-xl font-bold text-gray-800 mb-4">Share this article</h3>
                    <div class="flex space-x-4">
                        <a href="#" class="px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700">Facebook</a>
                        <a href="#" class="px-4 py-2 bg-blue-400 text-white rounded hover:bg-blue-500">Twitter</a>
                        <a href="#" class="px-4 py-2 bg-green-600 text-white rounded hover:bg-green-700">WhatsApp</a>
                        <a href="#" class="px-4 py-2 bg-blue-700 text-white rounded hover:bg-blue-800">LinkedIn</a>
                    </div>
                </div>
            </div>
        </article>
        
        <div class="max-w-4xl mx-auto mt-12">
            <h2 class="text-2xl font-bold text-gray-800 mb-6">Related Articles</h2>
            <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div class="bg-white rounded-lg shadow-md overflow-hidden">
                    <div class="h-48 bg-gray-200"></div>
                    <div class="p-4">
                        <h3 class="font-bold text-lg mb-2">Related news article placeholder</h3>
                        <p class="text-gray-600">Lorem ipsum dolor sit amet, consectetur adipiscing elit.</p>
                    </div>
                </div>
                <div class="bg-white rounded-lg shadow-md overflow-hidden">
                    <div class="h-48 bg-gray-200"></div>
                    <div class="p-4">
                        <h3 class="font-bold text-lg mb-2">Related news article placeholder</h3>
                        <p class="text-gray-600">Lorem ipsum dolor sit amet, consectetur adipiscing elit.</p>
                    </div>
                </div>
                <div class="bg-white rounded-lg shadow-md overflow-hidden">
                    <div class="h-48 bg-gray-200"></div>
                    <div class="p-4">
                        <h3 class="font-bold text-lg mb-2">Related news article placeholder</h3>
                        <p class="text-gray-600">Lorem ipsum dolor sit amet, consectetur adipiscing elit.</p>
                    </div>
                </div>
            </div>
        </div>
    </main>
    
    <footer class="bg-gray-800 text-white mt-12">
        <div class="container mx-auto px-4 py-12">
            <div class="grid grid-cols-1 md:grid-cols-4 gap-8">
                <div>
                    <h3 class="text-xl font-bold mb-4">NewsNet AI</h3>
                    <p class="text-gray-400">AI-powered news generation using Ollama models.</p>
                </div>
                <div>
                    <h4 class="font-bold mb-4">Categories</h4>
                    <ul class="space-y-2">
                        <li><a href="#" class="text-gray-400 hover:text-white">Business</a></li>
                        <li><a href="#" class="text-gray-400 hover:text-white">Technology</a></li>
                        <li><a href="#" class="text-gray-400 hover:text-white">Politics</a></li>
                        <li><a href="#" class="text-gray-400 hover:text-white">World</a></li>
                        <li><a href="#" class="text-gray-400 hover:text-white">Sports</a></li>
                    </ul>
                </div>
                <div>
                    <h4 class="font-bold mb-4">Company</h4>
                    <ul class="space-y-2">
                        <li><a href="#" class="text-gray-400 hover:text-white">About Us</a></li>
                        <li><a href="#" class="text-gray-400 hover:text-white">Contact</a></li>
                        <li><a href="#" class="text-gray-400 hover:text-white">Careers</a></li>
                        <li><a href="#" class="text-gray-400 hover:text-white">Privacy Policy</a></li>
                        <li><a href="#" class="text-gray-400 hover:text-white">Terms of Service</a></li>
                    </ul>
                </div>
                <div>
                    <h4 class="font-bold mb-4">Subscribe</h4>
                    <p class="text-gray-400 mb-4">Stay updated with our latest AI-generated news.</p>
                    <form>
                        <div class="flex">
                            <input type="email" placeholder="Your email" class="px-4 py-2 w-full rounded-l text-gray-900">
                            <button class="bg-blue-600 px-4 py-2 rounded-r hover:bg-blue-700">Subscribe</button>
                        </div>
                    </form>
                </div>
            </div>
            <div class="border-t border-gray-700 mt-8 pt-8 text-center text-gray-400">
                <p>&copy; {datetime.datetime.now().year} NewsNet AI. Powered by Ollama. All rights reserved.</p>
            </div>
        </div>
    </footer>
</body>
</html>'''
            
            # Save the HTML file
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(html_template)
            
            print(f"Article saved to: {filepath}")
            return filepath
        except Exception as e:
            print(f"Error saving HTML: {e}")
            return None
    
    def process_results(self, results):
        """Process the search results, convert to text, extract images, and generate articles"""
        processed_count = 0
        
        for result in results:
            try:
                url = result['url']
                title = result['title']
                source = result.get('source', 'Unknown Source')
                
                print(f"\nProcessing: {title}")
                print(f"URL: {url}")
                
                # Convert webpage to text
                text = self.convert_url_to_text(url)
                
                # Check if we have enough text content
                if len(text) < self.min_text_length:
                    print(f"Insufficient text content ({len(text)} chars). Skipping.")
                    continue
                
                # Extract main image
                image_url = self.extract_main_image(url)
                
                # Generate article using Ollama
                article_text = self.generate_article(text, title, image_url)
                
                if article_text:
                    # Save as HTML
                    filepath = self.save_as_html(article_text, title, url, image_url, source)
                    if filepath:
                        processed_count += 1
                        print(f"Successfully processed article: {title}")
                
            except Exception as e:
                print(f"Error processing result: {e}")
                continue
        
        return processed_count


def save_results(results, query, search_type):
    """Save results to both JSON and TXT formats"""
    filename = f"google_{search_type}_{query.replace(' ', '_')}"
    
    # Save as JSON
    with open(f"{filename}.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Save as readable TXT
    with open(f"{filename}.txt", 'w', encoding='utf-8') as f:
        f.write(f"=== {search_type.upper()} SEARCH RESULTS ===\n\n")
        for item in results:
            f.write(f"Title: {item['title']}\n")
            f.write(f"URL: {item['url']}\n")
            if 'source' in item:
                f.write(f"Source: {item['source']}\n")
            f.write("\n")


def main():
    try:
        print("=== Google Scraper with Ollama-Powered Article Generation ===")
        
        # Initialize Ollama Manager
        ollama_path = input("Enter path to Ollama directory (default: ./Ollama): ").strip()
        if not ollama_path:
            ollama_path = "./Ollama"
        
        ollama_manager = OllamaManager(ollama_path=ollama_path)
        
        # Start Ollama server
        if not ollama_manager.start_server():
            print("Failed to start Ollama server. Exiting.")
            return
        
        # Select and pull model
        print("\nAvailable models: gemma:2b, gemma2:2b, llama3.2:1b, phi3:mini")
        model_name = input("Enter model name to use (default: gemma:2b): ").strip()
        if not model_name:
            model_name = "gemma:2b"
        
        if not ollama_manager.pull_model(model_name):
            print(f"Failed to pull model '{model_name}'. Exiting.")
            return
        
        # Get search parameters
        query = input("\nEnter your search query: ")
        search_type = input("Enter search type (web/youtube/news): ").lower()
        num_pages = int(input("Enter number of pages to scrape (1-5): "))
        
        if search_type not in ['web', 'youtube', 'news']:
            print("Invalid search type. Using 'web' as default.")
            search_type = 'web'
            
        if num_pages < 1 or num_pages > 5:
            print("Number of pages must be between 1 and 5. Using 1 page.")
            num_pages = 1
        
        # Step 1: Scrape Google search results
        scraper = GoogleScraper()
        results = scraper.scrape(query, search_type, num_pages)
        
        # Step 2: Save raw results
        save_results(results, query, search_type)
        
        print(f"\nScraping completed!")
        print(f"Found {len(results)} {search_type} results")
        print(f"Results saved to google_{search_type}_{query.replace(' ', '_')}.json/txt")
        
        # Step 3: Process results to generate news articles
        process_option = input("\nDo you want to process results to generate news articles with Ollama? (y/n): ").lower()
        
        if process_option == 'y':
            processor = ContentProcessor(ollama_manager, model_name)
            processed_count = processor.process_results(results)
            
            print(f"\nProcessing completed!")
            print(f"Successfully processed {processed_count} out of {len(results)} results")
            print(f"Articles saved to 'blogs' folder")
        
        # Stop Ollama server
        ollama_manager.stop_server()
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
    
    # pip install selenium beautifulsoup4 requests ollama docling pillow