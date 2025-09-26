# AI-Powered Web Scraper and Article Generator

A Python application that scrapes Google search results (web, YouTube, and news) and generates AI-powered news articles using Ollama models. The tool converts web content to text, extracts images, and creates professional HTML articles with a modern design.

## Features

### Core Functionality
- **Google Search Scraping**: Scrapes web, YouTube video, and news search results
- **Content Processing**: Converts web pages to text using Docling
- **AI Article Generation**: Generates professional news articles using Ollama models
- **Image Extraction**: Automatically extracts main images from web pages
- **HTML Output**: Creates beautifully formatted HTML articles with Tailwind CSS

### Ollama Integration
- **Server Management**: Automatically starts and manages Ollama server
- **Model Management**: Downloads and manages AI models as needed
- **Multiple Model Support**: Compatible with various models (Gemma, Llama, Phi3, etc.)

## Requirements

### System Requirements
- Python 3.7+
- Chrome browser installed
- ChromeDriver (for Selenium)
- Ollama executable

### Python Dependencies
```bash
pip install selenium beautifulsoup4 requests ollama docling pillow
```

## Installation

1. **Clone or download this repository**

2. **Install Python dependencies**:
   ```bash
   pip install selenium beautifulsoup4 requests ollama docling pillow
   ```

3. **Download and install ChromeDriver**:
   - Download from [ChromeDriver Downloads](https://chromedriver.chromium.org/)
   - Ensure ChromeDriver version matches your Chrome browser version
   - Add ChromeDriver to your system PATH

4. **Download Ollama**:
   - Download from [Ollama website](https://ollama.ai/)
   - Extract to a folder (e.g., `./Ollama`)

## Usage

### Basic Usage

Run the script:
```bash
python Ai_Webscrap.py
```

Follow the interactive prompts:

1. **Specify Ollama path**: Enter the path to your Ollama directory (or press Enter for default `./Ollama`)

2. **Select AI model**: Choose from available models:
   - `gemma:2b` (default, lightweight)
   - `gemma2:2b`
   - `llama3.2:1b`
   - `phi3:mini`

3. **Enter search query**: Type your search terms

4. **Select search type**:
   - `web`: General web search
   - `youtube`: YouTube video search
   - `news`: News articles search

5. **Number of pages**: Choose 1-5 pages to scrape (10 results per page)

6. **Process results**: Choose whether to generate AI articles from the scraped content

### Output Files

The script generates several types of output:

#### Raw Search Results
- `google_{type}_{query}.json`: JSON format with all scraped data
- `google_{type}_{query}.txt`: Human-readable text format

#### Generated Articles
- Saved in the `blogs/` folder
- HTML files with professional formatting
- Includes extracted images and source attribution

## Classes and Components

### OllamaManager
Manages the Ollama server and model interactions:
- `start_server()`: Launches Ollama server
- `stop_server()`: Gracefully shuts down server
- `pull_model()`: Downloads AI models
- `generate()`: Generate text using simple API
- `chat_single()`: Chat-based text generation

### GoogleScraper
Handles Google search scraping:
- `scrape()`: Main scraping method
- `extract_web_results()`: Parse web search results
- `extract_youtube_results()`: Parse YouTube results
- `extract_news_results()`: Parse news articles

### ContentProcessor
Processes scraped content and generates articles:
- `convert_url_to_text()`: Converts web pages to plain text
- `extract_main_image()`: Finds the main image from a webpage
- `generate_article()`: Creates AI-generated articles
- `save_as_html()`: Saves articles as formatted HTML

## Configuration Options

### Ollama Settings
```python
ollama_manager = OllamaManager(
    ollama_path="./Ollama",  # Path to Ollama executable
    host="127.0.0.1",        # Server host
    port=11434               # Server port
)
```

### Chrome Options
The scraper runs in headless mode by default with optimizations:
- No sandbox mode
- GPU disabled for performance
- Incognito mode
- User agent spoofing

### Content Processing
- Minimum text length: 1000 characters (configurable)
- Article length: 500-800 words
- Image scoring algorithm for best image selection

## HTML Template Features

Generated articles include:
- **Professional Layout**: Modern news website design
- **Tailwind CSS**: Responsive and beautiful styling
- **Navigation Bar**: Mock navigation menu
- **Social Sharing**: Share buttons for major platforms
- **Related Articles**: Placeholder for related content
- **Footer**: Complete footer with categories and subscription form

## Error Handling

The application includes comprehensive error handling:
- Network timeouts and connection errors
- Missing or invalid web pages
- Ollama server failures
- Model download issues
- Content extraction failures

## Tips for Best Results

1. **Model Selection**:
   - Use `gemma:2b` for quick, lightweight generation
   - Use larger models for more detailed articles

2. **Search Queries**:
   - Be specific with search terms
   - Use quotes for exact phrases
   - Add relevant keywords for better results

3. **Performance**:
   - Start with 1-2 pages for testing
   - Increase pages for comprehensive coverage
   - Consider processing time for article generation

## Troubleshooting

### Common Issues

1. **ChromeDriver not found**:
   - Ensure ChromeDriver is in PATH
   - Match ChromeDriver version with Chrome browser

2. **Ollama server won't start**:
   - Check if port 11434 is available
   - Verify Ollama executable path
   - Ensure sufficient system resources

3. **Model download fails**:
   - Check internet connection
   - Verify available disk space
   - Try a smaller model

4. **No text extracted from webpage**:
   - Some sites block scraping
   - Try different search results
   - Check if site uses heavy JavaScript

## Security Considerations

- The scraper respects robots.txt implicitly through user-agent
- Includes delays between requests to avoid rate limiting
- Runs Chrome in sandboxed mode
- No credentials or personal data are stored

## Future Enhancements

Potential improvements:
- Support for more search engines
- Additional AI model providers
- Database storage for articles
- RSS feed generation
- Automatic categorization
- Multi-language support
- Scheduled scraping
- API endpoint creation

## License

This project is provided as-is for educational and research purposes. Please respect website terms of service and copyright when scraping content.

## Contributing

Contributions are welcome! Please consider:
- Adding new search engine support
- Improving content extraction
- Enhancing article templates
- Optimizing performance
- Adding tests

## Disclaimer

This tool is for educational purposes. Users are responsible for:
- Respecting website terms of service
- Following copyright laws
- Ethical use of scraped content
- Proper attribution of sources