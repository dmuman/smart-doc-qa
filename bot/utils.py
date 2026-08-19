import re


def format_for_telegram(text: str) -> str:
    """
    Converts standard LLM Markdown into Telegram-safe HTML.
    """
    if not text:
        return "I couldn't find enough information in the documents to answer that."

    # 1. Escape HTML special characters to prevent Telegram from crashing
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    
    # 2. Code blocks (```code```)
    text = re.sub(r'```(.*?)```', r'<pre><code>\1</code></pre>', text, flags=re.DOTALL)
    
    # 3. Inline code (`code`)
    text = re.sub(r'`(.*?)`', r'<code>\1</code>', text)
    
    # 4. Headers (### Header -> <b>Header</b>)
    text = re.sub(r'^(#{1,6})\s+(.+)$', r'<b>\2</b>', text, flags=re.MULTILINE)
    
    # 5. Bold (**text**)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    
    # 6. Italic (*text*)
    text = re.sub(r'\*(.+?)\*', r'<i>\1</i>', text)
    
    # 7. Lists (- item -> • item)
    text = re.sub(r'^\s*-\s+', '• ', text, flags=re.MULTILINE)
    
    return text.strip()