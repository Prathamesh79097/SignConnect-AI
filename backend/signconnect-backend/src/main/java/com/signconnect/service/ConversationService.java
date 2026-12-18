
package com.signconnect.service;

import com.signconnect.dto.ConversationRequest;
import com.signconnect.dto.ConversationResponse;
import com.signconnect.entity.Conversation;
import com.signconnect.entity.User;
import com.signconnect.repository.ConversationRepository;
import com.signconnect.repository.UserRepository;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;

import java.time.LocalDateTime;
import java.util.List;

@Service
public class ConversationService {

    private final ConversationRepository conversationRepository;
    private final UserRepository userRepository;

    public ConversationService(
            ConversationRepository conversationRepository,
            UserRepository userRepository
    ) {
        this.conversationRepository = conversationRepository;
        this.userRepository = userRepository;
    }

    private User getUser(String email) {
        return userRepository.findByEmail(email)
                .orElseThrow(() -> new ResponseStatusException(
                        HttpStatus.NOT_FOUND,
                        "User not found"
                ));
    }

    @Transactional
    public ConversationResponse createConversation(
            String email,
            ConversationRequest request
    ) {
        User user = getUser(email);

        Conversation conversation = new Conversation();
        conversation.setUserId(user.getUserId());
        conversation.setConversationTitle(request.getConversationTitle());
        conversation.setLanguage(request.getLanguage());
        conversation.setStartedAt(LocalDateTime.now());

        return ConversationResponse.from(
                conversationRepository.save(conversation)
        );
    }

    @Transactional(readOnly = true)
    public List<ConversationResponse> getUserConversations(String email) {
        User user = getUser(email);

        return conversationRepository
                .findAllByUserIdOrderByStartedAtDesc(user.getUserId())
                .stream()
                .map(ConversationResponse::from)
                .toList();
    }

    @Transactional(readOnly = true)
    public ConversationResponse getConversation(
            String email,
            Long conversationId
    ) {
        User user = getUser(email);

        Conversation conversation = conversationRepository
                .findByConversationIdAndUserId(
                        conversationId,
                        user.getUserId()
                )
                .orElseThrow(() -> new ResponseStatusException(
                        HttpStatus.NOT_FOUND,
                        "Conversation not found"
                ));

        return ConversationResponse.from(conversation);
    }

    @Transactional
    public ConversationResponse endConversation(
            String email,
            Long conversationId
    ) {
        User user = getUser(email);

        Conversation conversation = conversationRepository
                .findByConversationIdAndUserIdAndEndedAtIsNull(
                        conversationId,
                        user.getUserId()
                )
                .orElseThrow(() -> new ResponseStatusException(
                        HttpStatus.NOT_FOUND,
                        "Active conversation not found"
                ));

        conversation.setEndedAt(LocalDateTime.now());

        return ConversationResponse.from(
                conversationRepository.save(conversation)
        );
    }
}

