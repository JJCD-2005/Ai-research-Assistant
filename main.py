from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

class ResearchAssistant:
    def __init__(self):
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.7
        )
        self.conversation_history = []
    
    def chat(self, message: str) -> str:
        """Chat interactivo con memoria de conversación"""
        # Agregar el mensaje del usuario al historial
        self.conversation_history.append(("user", message))
        
        # Crear prompt con historial
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Eres un asistente de investigación experto y amigable.
            Ayudas a investigar temas en profundidad, respondes preguntas y 
            mantienes conversaciones coherentes recordando el contexto."""),
            *self.conversation_history
        ])
        
        chain = prompt | self.llm | StrOutputParser()
        response = chain.invoke({})
        
        # Agregar respuesta al historial
        self.conversation_history.append(("assistant", response))
        
        return response
    
    def clear_history(self):
        """Limpia el historial de conversación"""
        self.conversation_history = []
        print("✅ Historial limpiado\n")


def main():
    assistant = ResearchAssistant()
    
    print("=" * 80)
    print("🔍 ASISTENTE DE INVESTIGACIÓN INTERACTIVO")
    print("=" * 80)
    print("\nComandos disponibles:")
    print("  - 'salir' o 'exit': Terminar la conversación")
    print("  - 'limpiar' o 'clear': Limpiar historial de conversación")
    print("  - 'historial': Ver el historial de la conversación")
    print("=" * 80)
    print()
    
    while True:
        try:
            # Obtener input del usuario
            user_input = input("👤 Tú: ").strip()
            
            # Comandos especiales
            if user_input.lower() in ['salir', 'exit', 'quit']:
                print("\n👋 ¡Hasta luego! Gracias por usar el asistente.")
                break
            
            if user_input.lower() in ['limpiar', 'clear']:
                assistant.clear_history()
                continue
            
            if user_input.lower() == 'historial':
                print("\n📝 Historial de conversación:")
                for role, msg in assistant.conversation_history:
                    emoji = "👤" if role == "user" else "🤖"
                    print(f"{emoji} {role.capitalize()}: {msg[:100]}...")
                print()
                continue
            
            if not user_input:
                continue
            
            # Obtener respuesta del asistente
            print("\n🤖 Asistente: ", end="", flush=True)
            response = assistant.chat(user_input)
            print(response)
            print("\n" + "-" * 80 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 ¡Hasta luego!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()