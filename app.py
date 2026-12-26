"""
Flask Web Application for PR Review Agent
Simple backend for mentors to review student PRs
"""

from flask import Flask, render_template, request, jsonify, Response
from agent import PRReviewAgent
import ipaddress
import json
import os
import socket
import uuid
from datetime import datetime
import queue
import threading
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

app = Flask(__name__)

# Queue for Server-Sent Events
progress_queues = {}

# OpenAI client for summarization
openai_client = None


def get_openai_client():
    """Get or create OpenAI client"""
    global openai_client
    if openai_client is None:
        from openai import OpenAI
        from dotenv import load_dotenv
        load_dotenv()
        openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    return openai_client


def is_public_url(url):
    """Allow only http(s) addresses on the public internet, never internal ones"""
    parts = urlparse(url)
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        return False
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, None)}
    except OSError:
        return False
    return bool(addresses) and all(ipaddress.ip_address(a).is_global for a in addresses)


def get_public_page(url, headers, max_redirects=3):
    """Fetch a page and check every redirect target before following it"""
    for _ in range(max_redirects + 1):
        if not is_public_url(url):
            raise ValueError('Only public web pages can be used as an assignment')
        response = requests.get(url, headers=headers, timeout=15, allow_redirects=False)
        if not response.is_redirect:
            return response
        url = urljoin(url, response.headers['Location'])
    raise ValueError('Too many redirects')


def fetch_assignment_content(url):
    """Fetch and extract text content from assignment URL"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = get_public_page(url, headers)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header']):
            element.decompose()
        
        # Get text content
        text = soup.get_text(separator='\n', strip=True)
        
        # Clean up whitespace
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = '\n'.join(lines)
        
        # Get page title
        title = soup.title.string if soup.title else 'Assignment'
        title = title.strip() if title else 'Assignment'
        
        return {
            'success': True,
            'title': title,
            'content': text
        }
        
    except requests.exceptions.Timeout:
        return {'success': False, 'error': 'Assignment page took too long to load'}
    except requests.exceptions.ConnectionError:
        return {'success': False, 'error': 'Cannot connect to assignment page'}
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            return {'success': False, 'error': 'Assignment page not found'}
        elif e.response.status_code == 403:
            return {'success': False, 'error': 'Assignment page requires authentication'}
        else:
            return {'success': False, 'error': f'Cannot fetch assignment page (HTTP {e.response.status_code})'}
    except Exception as e:
        return {'success': False, 'error': f'Error fetching assignment: {str(e)}'}


def summarize_content(content, max_chars=10000):
    """Summarize content if it exceeds max_chars"""
    if len(content) <= max_chars:
        return content, False
    
    try:
        client = get_openai_client()
        
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant that summarizes assignment instructions. Keep all important requirements, constraints, and technical details. Remove redundant or irrelevant content."
                },
                {
                    "role": "user",
                    "content": f"Summarize these assignment instructions, keeping all technical requirements:\n\n{content[:20000]}"
                }
            ],
            temperature=0.3,
            max_tokens=2000
        )
        
        summary = response.choices[0].message.content
        return summary, True
        
    except Exception as e:
        # If summarization fails, truncate
        return content[:max_chars] + "\n\n[Content truncated due to length]", True


def detect_ai_usage(pr_data, assignment_content=None):
    """Detect likelihood of AI usage in code submission"""
    try:
        client = get_openai_client()
        
        # Prepare code content
        files_text = "\n\n".join([
            f"=== File: {f['filename']} ===\n{f['content']}" 
            for f in pr_data['files']
        ])
        
        context = ""
        if assignment_content:
            context = f"\nAssignment context:\n{assignment_content}\n"
        
        prompt = f"""You are an expert at detecting AI-generated code. Analyze this student submission for signs of AI usage.

{context}
Student's code:
{files_text}

DETECTION CRITERIA:
1. Unusually detailed/perfect comments for beginner level
2. Very descriptive variable names beyond typical student level
3. Overly complex patterns for simple problems
4. Perfect error handling in basic exercises
5. Typical AI comment patterns like "Initialize variables", "Handle edge cases"
6. Zero simple mistakes (typos, basic syntax errors)
7. Advanced best practices not taught yet

Return ONLY JSON:
{{
    "likelihood_percentage": 0-100,
    "confidence": "low" or "medium" or "high",
    "assessment": "Brief overall assessment",
    "suspicious_files": [
        {{
            "filename": "file.js",
            "reason": "Why this file looks AI-generated"
        }}
    ],
    "indicators": ["indicator 1", "indicator 2"]
}}

Be fair and objective. Only flag clear signs, not just good code quality.
"""
        
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert at detecting AI-generated code. Be objective and fair. Good code doesn't always mean AI usage."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        return {'success': True, 'data': result}
        
    except Exception as e:
        return {'success': False, 'error': f'AI detection failed: {str(e)}'}


def run_automated_tests(pr_data, assignment_content=None):
    """Ask the model to trace test cases by hand. The code is never executed."""
    try:
        client = get_openai_client()
        
        # Prepare code content
        files_text = "\n\n".join([
            f"=== File: {f['filename']} ===\n{f['content']}" 
            for f in pr_data['files']
        ])
        
        assignment_context = "General code review" if not assignment_content else assignment_content
        
        prompt = f"""You are an automated testing system. Your job is to:
1. Understand what the code should do based on the assignment
2. Generate appropriate test cases
3. Simulate running the code with those test cases
4. Report results

ASSIGNMENT:
{assignment_context}

STUDENT'S CODE:
{files_text}

INSTRUCTIONS:
- Generate 5-8 test cases covering:
  * Normal/typical inputs
  * Edge cases (empty, null, boundary values)
  * Invalid inputs
- Simulate executing the code (trace through logic mentally)
- Determine if each test would pass or fail
- Be realistic - consider common mistakes students make

Return ONLY JSON:
{{
    "test_results": [
        {{
            "test_name": "Descriptive name",
            "status": "passed" or "failed" or "error",
            "input": "Input value as string",
            "expected": "Expected output as string",
            "got": "Actual output as string",
            "error": "Error message if status is error (optional)"
        }}
    ],
    "summary": "Brief summary of test results"
}}

Be thorough but fair. Base results on actual code logic.
"""
        
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            messages=[
                {
                    "role": "system",
                    "content": "You are an automated testing system that simulates code execution. Be accurate and thorough."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        
        # Calculate statistics
        test_results = result.get('test_results', [])
        total_tests = len(test_results)
        passed = sum(1 for t in test_results if t['status'] == 'passed')
        failed = total_tests - passed
        pass_rate = round((passed / total_tests * 100) if total_tests > 0 else 0)
        
        return {
            'success': True,
            'data': {
                'total_tests': total_tests,
                'passed': passed,
                'failed': failed,
                'pass_rate': pass_rate,
                'test_results': test_results,
                'summary': result.get('summary', '')
            }
        }
        
    except Exception as e:
        return {'success': False, 'error': f'Automated testing failed: {str(e)}'}


def log_progress(request_id, status, message, data=None):
    """Send progress update to frontend"""
    q = progress_queues.get(request_id)
    if q:
        event = {
            'status': status,
            'message': message,
            'timestamp': datetime.now().isoformat(),
            'data': data
        }
        q.put(event)


def review_pr_async(request_id, pr_url, assignment_url=None, check_ai_usage=False, run_tests=False):
    """Run PR review in background thread"""
    assignment_content = None
    assignment_title = None
    
    try:
        # Step 1: Fetch assignment if URL provided
        if assignment_url:
            log_progress(request_id, 'info', 'Fetching assignment page...')
            
            result = fetch_assignment_content(assignment_url)
            
            if not result['success']:
                log_progress(request_id, 'error', result['error'])
                log_progress(request_id, 'DONE', '')
                return
            
            assignment_title = result['title']
            assignment_content = result['content']
            
            # Summarize if too long
            if len(assignment_content) > 10000:
                log_progress(request_id, 'info', 'Summarizing assignment content...')
                assignment_content, was_summarized = summarize_content(assignment_content)
                if was_summarized:
                    log_progress(request_id, 'success', 'Assignment content summarized')
            
            log_progress(request_id, 'success', f'Assignment loaded: {assignment_title}')
        
        # Step 2: Initialize agent
        log_progress(request_id, 'info', 'Initializing agent...')
        
        try:
            agent = PRReviewAgent()
        except Exception as e:
            log_progress(request_id, 'error', f'Failed to initialize: {str(e)}')
            log_progress(request_id, 'DONE', '')
            return
        
        # Step 3: Fetch PR
        log_progress(request_id, 'info', 'Fetching PR data from GitHub...')
        
        try:
            pr_data = agent.get_pr_files(pr_url)
        except ValueError as e:
            log_progress(request_id, 'error', str(e))
            log_progress(request_id, 'DONE', '')
            return
        except Exception as e:
            if '404' in str(e) or 'Not Found' in str(e):
                log_progress(request_id, 'error', 'PR not found. It may be private or the URL is incorrect.')
            elif '403' in str(e) or 'Forbidden' in str(e):
                log_progress(request_id, 'error', 'Access denied. Check your GitHub token permissions.')
            else:
                log_progress(request_id, 'error', f'GitHub error: {str(e)}')
            log_progress(request_id, 'DONE', '')
            return
        
        if not pr_data:
            log_progress(request_id, 'error', 'No reviewable files found in PR')
            log_progress(request_id, 'DONE', '')
            return
        
        # Log file names
        file_names = [f['filename'] for f in pr_data['files']]
        log_progress(request_id, 'success', f'Found {len(pr_data["files"])} file(s): {", ".join(file_names)}')
        
        # Step 4: Prepare assignment description
        if assignment_content:
            assignment = f"""
Assignment: {assignment_title}

Instructions:
{assignment_content}

Review this code submission based on the above assignment requirements.
"""
        else:
            assignment = """
Review this code submission for:
- Code quality and best practices
- Algorithm correctness
- Error handling
- Code readability and documentation
"""
        
        # Step 5: Analyze with OpenAI
        log_progress(request_id, 'info', 'Analyzing code with AI...')
        
        try:
            feedback = agent.analyze_with_openai(pr_data, assignment)
        except Exception as e:
            if 'rate_limit' in str(e).lower():
                log_progress(request_id, 'error', 'OpenAI rate limit reached. Please try again later.')
            elif 'api_key' in str(e).lower():
                log_progress(request_id, 'error', 'OpenAI API key error. Check your configuration.')
            else:
                log_progress(request_id, 'error', f'AI analysis failed: {str(e)}')
            log_progress(request_id, 'DONE', '')
            return
        
        if not feedback:
            log_progress(request_id, 'error', 'Analysis failed')
            log_progress(request_id, 'DONE', '')
            return
        
        log_progress(request_id, 'success', f'Analysis complete - Score: {feedback["overall_score"]}/100')
        
        # Step 6: AI usage detection (if requested)
        ai_detection_result = None
        if check_ai_usage:
            log_progress(request_id, 'info', 'Checking for AI usage...')
            
            ai_result = detect_ai_usage(pr_data, assignment_content)
            
            if ai_result['success']:
                ai_detection_result = ai_result['data']
                likelihood = ai_detection_result['likelihood_percentage']
                log_progress(request_id, 'success', f'AI detection complete - Likelihood: {likelihood}%')
            else:
                log_progress(request_id, 'error', f'AI detection failed: {ai_result["error"]}')
        
        # Step 7: Automated testing (if requested)
        test_results = None
        if run_tests:
            log_progress(request_id, 'info', 'Tracing test cases (the code is not executed)...')
            
            test_result = run_automated_tests(pr_data, assignment_content)
            
            if test_result['success']:
                test_results = test_result['data']
                pass_rate = test_results['pass_rate']
                log_progress(request_id, 'success', f'Traced tests complete - Pass rate: {pass_rate}%')
            else:
                log_progress(request_id, 'error', f'Testing failed: {test_result["error"]}')
        
        # Prepare files info for results
        files_info = [
            {
                'filename': f['filename'],
                'additions': f['additions'],
                'deletions': f['deletions'],
                'changes': f['changes']
            }
            for f in pr_data['files']
        ]
        
        # Step 8: Send final result
        log_progress(request_id, 'complete', 'Review completed', {
            'score': feedback['overall_score'],
            'decision': feedback['decision'],
            'summary': feedback['summary'],
            'strengths': feedback['strengths'],
            'issues': feedback['issues'],
            'additional_suggestions': feedback.get('additional_suggestions', []),
            'detailed_feedback': feedback['detailed_feedback'],
            'pr_url': pr_url,
            'pr_title': pr_data.get('pr_title', 'N/A'),
            'pr_author': pr_data.get('author', 'N/A'),
            'assignment_title': assignment_title,
            'assignment_url': assignment_url,
            'files': files_info,
            'ai_detection': ai_detection_result,
            'test_results': test_results
        })
        
    except Exception as e:
        log_progress(request_id, 'error', f'Unexpected error: {str(e)}')
    finally:
        log_progress(request_id, 'DONE', '')


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/api/review', methods=['POST'])
def start_review():
    """Start PR review"""
    data = request.get_json(silent=True) or {}
    
    pr_url = data.get('pr_url', '').strip()
    assignment_url = data.get('assignment_url', '').strip() or None
    check_ai_usage = data.get('check_ai_usage', False)
    run_tests = data.get('run_tests', False)
    
    # Validate PR URL
    if not pr_url:
        return jsonify({'error': 'PR URL is required'}), 400
    
    if not pr_url.startswith('https://github.com/'):
        return jsonify({'error': 'Invalid GitHub PR URL'}), 400
    
    if '/pull/' not in pr_url:
        return jsonify({'error': 'URL must be a pull request'}), 400
    
    # Validate assignment URL if provided
    if assignment_url:
        if not assignment_url.startswith(('http://', 'https://')):
            return jsonify({'error': 'Invalid assignment URL'}), 400
    
    # Generate unique request ID
    request_id = uuid.uuid4().hex
    
    # Create queue for this request
    progress_queues[request_id] = queue.Queue()
    
    # Start review in background thread
    thread = threading.Thread(
        target=review_pr_async,
        args=(request_id, pr_url, assignment_url, check_ai_usage, run_tests)
    )
    thread.daemon = True
    thread.start()
    
    return jsonify({'request_id': request_id})


@app.route('/api/progress/<request_id>')
def progress(request_id):
    """SSE endpoint for progress updates"""
    def generate():
        q = progress_queues.get(request_id)
        if not q:
            yield f"data: {json.dumps({'status': 'error', 'message': 'Invalid request ID'})}\n\n"
            return
        
        try:
            while True:
                message = q.get(timeout=120)
                if message['status'] == 'DONE':
                    break
                yield f"data: {json.dumps(message)}\n\n"
        except queue.Empty:
            yield f"data: {json.dumps({'status': 'error', 'message': 'Request timeout'})}\n\n"
        finally:
            if request_id in progress_queues:
                del progress_queues[request_id]
    
    return Response(
        generate(),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
            'Connection': 'keep-alive'
        }
    )


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})


if __name__ == '__main__':
    app.run(port=int(os.getenv('PORT', '5000')))
